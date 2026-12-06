
import argparse
import sys
import gc
import json
import math
import hashlib
import shutil
import statistics
import importlib.metadata

from datetime import datetime, timezone
from pathlib import Path

import torch

from datasets import Dataset

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
    set_seed
)

from peft import LoraConfig, TaskType

from trl import GRPOConfig, GRPOTrainer

import os
import re
import zipfile
import tempfile

from huggingface_hub import HfApi, hf_hub_download



ROOT = Path(
    "/kaggle/working/Scientific_GRPO_Research"
)

PROJECT = ROOT / "source" / "project"

SCRIPT_DIR = ROOT / "source" / "controlled_scripts"

CONTROLLED_DIR = (
    ROOT / "experiments" / "controlled_grpo"
)

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "frozen" / "heldout_v1"))
sys.path.insert(0, str(SCRIPT_DIR))

from answer_extractor import evaluate_response
from reward_v2 import evaluate_reward
from recovered_prompt import build_prompt

exec(
    compile(
        (SCRIPT_DIR / "graded_reward.py").read_text(),
        "graded_reward.py",
        "exec"
    )
)


# ============================================================
# 1. FILE INTEGRITY UTILITIES
# ============================================================

def sha256_file(path):

    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(data):

    return hashlib.sha256(
        json.dumps(
            data,
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()


def atomic_json(path, data):

    path = Path(path)

    temporary = path.with_name(
        path.name + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=4,
            default=str
        )
    )

    temporary.replace(path)


def load_json(path):

    return json.loads(
        Path(path).read_text()
    )


# ============================================================
# 2. LOAD AND VERIFY THE FROZEN PROTOCOL
# ============================================================

protocol = load_json(
    CONTROLLED_DIR / "protocol.json"
)

MODEL_ID = protocol["model"]
REVISION = protocol["revision"]

MAX_STEPS = protocol["training_steps_per_arm"]
GROUP_SIZE = protocol["num_generations"]

SEED = protocol["training_seed"]

DATA_DIR = PROJECT / "data" / "grpo_v1"

train_data = load_json(
    DATA_DIR / "train.json"
)

validation_data = load_json(
    DATA_DIR / "validation.json"
)

assert len(train_data) == 1000
assert len(validation_data) == 100

assert fingerprint(train_data) == (
    protocol["dataset_fingerprints"]["train"]
)

assert fingerprint(validation_data) == (
    protocol["dataset_fingerprints"]["validation"]
)

assert sha256_file(
    CONTROLLED_DIR / "fresh_test.json"
) == (
    protocol["dataset_fingerprints"]["fresh_test_file"]
)

assert MAX_STEPS == 200
assert GROUP_SIZE == 4
assert SEED == 42

assert protocol["learning_rate"] == 2e-5
assert protocol["temperature"] == 0.7
assert protocol["top_p"] == 0.95

assert protocol["max_completion_length"] == 512
assert protocol["lora_rank"] == 8
assert protocol["lora_alpha"] == 16
assert protocol["beta"] == 0.0

print("Frozen protocol verified.")

# The fresh test dataset is not used for training.


# ============================================================
# 3. VALIDATE THE TRAINING ENVIRONMENT
# ============================================================

def verify_environment():

    assert torch.cuda.is_available(), (
        "GPU unavailable. Connect to a GPU runtime first."
    )

    assert torch.cuda.device_count() == 1, (
        "This protocol expects a single GPU."
    )

    packages = [
        "torch",
        "transformers",
        "trl",
        "peft",
        "accelerate",
        "datasets",
        "pint",
        "huggingface_hub",
        "numpy",
        "tokenizers",
        "safetensors"
    ]

    versions = {
        package: importlib.metadata.version(package)
        for package in packages
    }

    source_paths = [
        Path(__file__),
        SCRIPT_DIR / "recovered_prompt.py",
        SCRIPT_DIR / "graded_reward.py",
        PROJECT / "reward_v2.py",
        PROJECT / "frozen" / "heldout_v1" / "verifier.py",
        PROJECT / "frozen" / "heldout_v1" / "answer_extractor.py"
    ]

    environment = {
        "python": sys.version.split()[0],
        "packages": versions,
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "protocol_sha256": sha256_file(
            CONTROLLED_DIR / "protocol.json"
        ),
        "source_hashes": {
            path.name: sha256_file(path)
            for path in source_paths
        }
    }

    lock_path = CONTROLLED_DIR / "environment_lock.json"

    if lock_path.exists():

        previous = load_json(lock_path)

        if previous != environment:

            print("Previous environment:")
            print(json.dumps(previous, indent=2))

            print("Current environment:")
            print(json.dumps(environment, indent=2))

            raise RuntimeError(
                "Environment changed. Review before continuing."
            )

    else:

        atomic_json(lock_path, environment)

        requirements = "\n".join(
            f"{package}=={version}"
            for package, version in versions.items()
            if package != "torch"
        )

        (
            CONTROLLED_DIR / "requirements-locked.txt"
        ).write_text(requirements + "\n")

    print("Training environment verified.")
    print("GPU:", environment["gpu"])

    return environment


# ============================================================
# 4. BUILD IDENTICAL TRAINING DATASET
# ============================================================

def prepare_dataset():

    dataset = Dataset.from_list([
        {
            "prompt": [
                {
                    "role": "user",
                    "content": build_prompt(p["question"])
                }
            ],
            "problem_id": p["id"],
            "answer": p["answer"],
            "unit": p["unit"],
            "tolerance": p["tolerance"]
        }
        for p in train_data
    ])

    assert len(dataset) == 1000

    return dataset


# ============================================================
# 5. SHARED REWARD WRAPPER
# ============================================================

def create_reward(reward_type, rollout_log):

    def reward_function(
        completions,
        problem_id,
        answer,
        unit,
        tolerance,
        **kwargs
    ):

        rewards = []

        for completion, pid, a, u, t in zip(
            completions,
            problem_id,
            answer,
            unit,
            tolerance
        ):

            if isinstance(completion, list):
                response = completion[0]["content"]
            else:
                response = completion

            problem = {
                "answer": a,
                "unit": u,
                "tolerance": t
            }

            strict = evaluate_reward(
                response,
                problem,
                evaluate_response
            )

            binary_score = float(strict["reward"])

            if reward_type == "binary":
                assigned_reward = binary_score
            else:
                assigned_reward = graded_scientific_reward(
                    response,
                    problem
                )

            assert 0 <= assigned_reward <= 1

            assert (
                assigned_reward == 1.0
            ) == (
                binary_score == 1.0
            )

            rewards.append(assigned_reward)

            rollout_log.append({
                "rollout_index": len(rollout_log),
                "problem_id": pid,
                "response": response,
                "extracted_answer": strict["extracted_answer"],
                "format_error": strict["format_error"],
                "strict_correct": strict["correct"],
                "binary_reward": binary_score,
                "assigned_reward": assigned_reward
            })

        return rewards

    reward_function.__name__ = (
        reward_type + "_scientific_reward"
    )

    return reward_function


# ============================================================
# 6. VERIFY COMPLETE CHECKPOINTS
# ============================================================

def verify_checkpoint(checkpoint):

    checkpoint = Path(checkpoint)

    marker = checkpoint / "complete.json"

    if not marker.exists():
        return False

    try:

        manifest = load_json(marker)

        step = int(
            checkpoint.name.split("-")[-1]
        )

        assert manifest["step"] == step

        for name, expected_hash in (
            manifest["file_hashes"].items()
        ):

            path = checkpoint / name

            assert path.is_file()

            assert sha256_file(path) == expected_hash

        state = load_json(
            checkpoint / "trainer_state.json"
        )

        rollouts = load_json(
            checkpoint / "rollouts_snapshot.json"
        )

        assert state["global_step"] == step

        assert len(rollouts) == step * GROUP_SIZE

        assert [
            r["rollout_index"] for r in rollouts
        ] == list(range(len(rollouts)))

        return True

    except Exception as error:

        print(
            "Checkpoint verification failed:",
            checkpoint.name,
            str(error)
        )

        return False


def find_latest_checkpoint(arm_dir):

    checkpoints = sorted(
        arm_dir.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]),
        reverse=True
    )

    for checkpoint in checkpoints:

        if verify_checkpoint(checkpoint):
            return checkpoint

    return None


def quarantine_incomplete_checkpoints(arm_dir):

    quarantine = arm_dir / "incomplete_checkpoints"

    for checkpoint in arm_dir.glob("checkpoint-*"):

        if verify_checkpoint(checkpoint):
            continue

        quarantine.mkdir(exist_ok=True)

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S%f")

        destination = quarantine / (
            checkpoint.name + "_" + timestamp
        )

        checkpoint.rename(destination)

        print(
            "Preserved incomplete checkpoint:",
            destination.name
        )


# ============================================================
# 7. PERSISTENT CHECKPOINT CALLBACK
# ============================================================

class PersistentCheckpointCallback(TrainerCallback):

    def __init__(self, rollout_log):

        self.rollout_log = rollout_log

    def on_save(
        self,
        args,
        state,
        control,
        **kwargs
    ):

        step = state.global_step

        checkpoint = (
            Path(args.output_dir)
            / f"checkpoint-{step}"
        )

        assert checkpoint.exists()

        required = [
            "adapter_config.json",
            "trainer_state.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth"
        ]

        for filename in required:

            assert (
                checkpoint / filename
            ).exists(), (
                "Missing checkpoint file: " + filename
            )

        adapter_exists = any(
            (checkpoint / name).exists()
            for name in [
                "adapter_model.safetensors",
                "adapter_model.bin"
            ]
        )

        assert adapter_exists

        assert len(self.rollout_log) == (
            step * GROUP_SIZE
        ), "Rollout count does not match checkpoint step."

        atomic_json(
            checkpoint / "rollouts_snapshot.json",
            self.rollout_log
        )

        file_hashes = {}

        for path in checkpoint.rglob("*"):

            if not path.is_file():
                continue

            if path.name == "complete.json":
                continue

            file_hashes[
                str(path.relative_to(checkpoint))
            ] = sha256_file(path)

        manifest = {
            "step": step,
            "rollouts": len(self.rollout_log),
            "file_hashes": file_hashes,
            "saved_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        # The checkpoint is marked complete only after
        # all model and training files have been saved.

        atomic_json(
            checkpoint / "complete.json",
            manifest
        )

        assert verify_checkpoint(checkpoint)

        backup_checkpoint(checkpoint)

        print(
            f"\nPERSISTENT CHECKPOINT VERIFIED: STEP {step}"
        )

        stop_after = int(
            os.environ.get("GRPO_STOP_AFTER_STEP", "0")
        )

        if stop_after and step >= stop_after:

            print(
                f"Controlled pause at step {step}.",
                flush=True
            )

            control.should_training_stop = True

        return control


# ============================================================
# 8. FINALIZE AND SUMMARIZE TRAINING
# ============================================================

def finalize_experiment(
    arm_dir,
    checkpoint,
    reward_type
):

    assert verify_checkpoint(checkpoint)

    state = load_json(
        checkpoint / "trainer_state.json"
    )

    rollouts = load_json(
        checkpoint / "rollouts_snapshot.json"
    )

    assert state["global_step"] == MAX_STEPS

    assert len(rollouts) == MAX_STEPS * GROUP_SIZE

    history = [
        h for h in state["log_history"]
        if "grad_norm" in h
    ]

    assert len(history) == MAX_STEPS

    nonzero = sum(
        math.isfinite(h["grad_norm"])
        and h["grad_norm"] > 0
        for h in history
    )

    nonfinite = sum(
        not math.isfinite(h["grad_norm"])
        for h in history
    )

    zero_std = [
        h["frac_reward_zero_std"]
        for h in history
        if "frac_reward_zero_std" in h
    ]

    final_adapter = arm_dir / "final_adapter"

    final_adapter.mkdir(exist_ok=True)

    for filename in [
        "adapter_config.json",
        "adapter_model.safetensors",
        "adapter_model.bin"
    ]:

        source = checkpoint / filename

        if source.exists():

            shutil.copy2(
                source,
                final_adapter / filename
            )

    # Check final adapter weights.

    safetensors_path = (
        final_adapter / "adapter_model.safetensors"
    )

    if safetensors_path.exists():

        from safetensors.torch import load_file

        weights = load_file(
            str(safetensors_path),
            device="cpu"
        )

    else:

        weights = torch.load(
            final_adapter / "adapter_model.bin",
            map_location="cpu",
            weights_only=True
        )

    all_finite = all(
        torch.isfinite(p).all().item()
        for p in weights.values()
    )

    b_weights = [
        p.float()
        for name, p in weights.items()
        if "lora_B" in name
    ]

    assert b_weights

    weight_norm = math.sqrt(sum(
        p.square().sum().item()
        for p in b_weights
    ))

    summary = {
        "reward_type": reward_type,
        "seed": SEED,
        "optimization_steps": state["global_step"],
        "generated_completions": len(rollouts),
        "recorded_gradient_steps": len(history),
        "nonzero_gradient_steps": nonzero,
        "nonfinite_gradient_steps": nonfinite,
        "informative_gradient_rate": nonzero / len(history),
        "mean_mixed_group_rate": (
            1 - statistics.mean(zero_std)
            if zero_std else None
        ),
        "mean_assigned_reward": statistics.mean(
            r["assigned_reward"] for r in rollouts
        ),
        "strict_rollout_accuracy": statistics.mean(
            r["binary_reward"] for r in rollouts
        ),
        "partial_reward_completions": sum(
            0 < r["assigned_reward"] < 1
            for r in rollouts
        ),
        "format_errors": sum(
            r["format_error"]
            for r in rollouts
        ),
        "lora_b_weight_norm": weight_norm,
        "all_adapter_weights_finite": all_finite,
        "final_checkpoint": checkpoint.name
    }

    atomic_json(
        arm_dir / "training_history.json",
        state["log_history"]
    )

    atomic_json(
        arm_dir / "training_rollouts.json",
        rollouts
    )

    atomic_json(
        arm_dir / "training_summary.json",
        summary
    )

    assert nonfinite == 0
    assert all_finite

    print("\nFINAL TRAINING SUMMARY")
    print("=" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


# ============================================================
# 9. TRAIN OR RESUME AN EXPERIMENT
# ============================================================



BACKUP_REPO = os.environ["GRPO_BACKUP_REPO"]

backup_api = HfApi(
    token=os.environ["GRPO_BACKUP_TOKEN"]
)


def verify_backup_repository():

    info = backup_api.repo_info(
        repo_id=BACKUP_REPO,
        repo_type="model"
    )

    assert info.private, (
        "Checkpoint repository is not private."
    )


def remote_exists(filename):

    return backup_api.file_exists(
        repo_id=BACKUP_REPO,
        filename=filename,
        repo_type="model"
    )


def download_remote(filename):

    return Path(hf_hub_download(
        repo_id=BACKUP_REPO,
        filename=filename,
        repo_type="model",
        token=os.environ["GRPO_BACKUP_TOKEN"],
        force_download=True
    ))


def restore_environment_lock():

    verify_backup_repository()

    filename = "environment_lock.json"

    if remote_exists(filename):

        remote = download_remote(filename)

        local = CONTROLLED_DIR / filename

        if local.exists():

            assert (
                sha256_file(local)
                == sha256_file(remote)
            ), "Environment lock conflict."

        else:

            shutil.copy2(remote, local)

        print("Remote environment lock restored.")


def persist_environment_lock():

    filename = "environment_lock.json"

    local = CONTROLLED_DIR / filename

    if not remote_exists(filename):

        backup_api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=filename,
            repo_id=BACKUP_REPO,
            repo_type="model",
            commit_message="Lock controlled training environment"
        )

    remote = download_remote(filename)

    assert sha256_file(remote) == sha256_file(local)

    print("Persistent environment lock verified.")


def backup_checkpoint(checkpoint):

    checkpoint = Path(checkpoint)

    assert verify_checkpoint(checkpoint)

    arm_name = checkpoint.parent.name

    remote_name = (
        f"{arm_name}/{checkpoint.name}.zip"
    )

    if remote_exists(remote_name):

        existing = download_remote(remote_name)

        with zipfile.ZipFile(existing) as z:

            remote_marker = json.loads(
                z.read("complete.json")
            )

        assert remote_marker == load_json(
            checkpoint / "complete.json"
        ), "Conflicting remote checkpoint."

        print("Remote checkpoint already exists:", remote_name)

        return

    with tempfile.TemporaryDirectory() as temp:

        archive_path = Path(temp) / (
            checkpoint.name + ".zip"
        )

        with zipfile.ZipFile(
            archive_path,
            "w",
            compression=zipfile.ZIP_STORED
        ) as z:

            for path in checkpoint.rglob("*"):

                if path.is_file():

                    z.write(
                        path,
                        str(path.relative_to(checkpoint))
                    )

        with zipfile.ZipFile(archive_path) as z:

            assert z.testzip() is None

        backup_api.upload_file(
            path_or_fileobj=str(archive_path),
            path_in_repo=remote_name,
            repo_id=BACKUP_REPO,
            repo_type="model",
            commit_message=f"Backup {arm_name} {checkpoint.name}"
        )

        assert remote_exists(remote_name)

    print(
        "\nREMOTE CHECKPOINT BACKUP COMPLETE:",
        remote_name,
        flush=True
    )


def restore_remote_checkpoint(arm_dir):

    files = backup_api.list_repo_files(
        repo_id=BACKUP_REPO,
        repo_type="model"
    )

    pattern = (
        re.escape(arm_dir.name)
        + r"/checkpoint-(\d+)\.zip"
    )

    candidates = []

    for filename in files:

        match = re.fullmatch(pattern, filename)

        if match:

            candidates.append(
                (int(match.group(1)), filename)
            )

    if not candidates:

        print("No remote checkpoint found.")

        return

    step, remote_name = max(candidates)

    archive_path = download_remote(remote_name)

    with tempfile.TemporaryDirectory(
        dir=str(CONTROLLED_DIR)
    ) as temp:

        recovered = (
            Path(temp) / f"checkpoint-{step}"
        )

        recovered.mkdir()

        with zipfile.ZipFile(archive_path) as z:

            assert z.testzip() is None

            for member in z.infolist():

                destination = (
                    recovered / member.filename
                ).resolve()

                assert destination.is_relative_to(
                    recovered.resolve()
                )

            z.extractall(recovered)

        assert verify_checkpoint(recovered), (
            "Remote checkpoint integrity failed."
        )

        destination = arm_dir / recovered.name

        if destination.exists():

            assert verify_checkpoint(destination)

            assert load_json(
                destination / "complete.json"
            ) == load_json(
                recovered / "complete.json"
            )

        else:

            shutil.move(
                str(recovered),
                str(destination)
            )

    print(
        f"REMOTE CHECKPOINT VERIFIED: STEP {step}",
        flush=True
    )



def train_experiment(reward_type):

    assert reward_type in ["binary", "graded"]

    restore_environment_lock()

    environment = verify_environment()

    persist_environment_lock()

    arm_dir = (
        CONTROLLED_DIR
        / f"{reward_type}_seed_{SEED}"
    )

    arm_dir.mkdir(parents=True, exist_ok=True)

    quarantine_incomplete_checkpoints(arm_dir)

    restore_remote_checkpoint(arm_dir)

    checkpoint = find_latest_checkpoint(arm_dir)

    if checkpoint is not None:

        backup_checkpoint(checkpoint)

    rollout_log = []

    if checkpoint is not None:

        step = int(
            checkpoint.name.split("-")[-1]
        )

        rollout_log.extend(
            load_json(
                checkpoint / "rollouts_snapshot.json"
            )
        )

        if step == MAX_STEPS:

            print("Training already completed.")

            return finalize_experiment(
                arm_dir,
                checkpoint,
                reward_type
            )

        print(
            f"Resuming {reward_type} GRPO from step {step}."
        )

    else:

        print(
            f"Starting {reward_type} GRPO from step zero."
        )

    resume_history_path = (
        arm_dir / "session_history.json"
    )

    session_history = (
        load_json(resume_history_path)
        if resume_history_path.exists()
        else []
    )

    session_history.append({
        "started_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "resume_checkpoint": (
            checkpoint.name if checkpoint else None
        ),
        "existing_rollouts": len(rollout_log)
    })

    atomic_json(
        resume_history_path,
        session_history
    )

    gc.collect()
    torch.cuda.empty_cache()

    set_seed(SEED)

    HF_TOKEN = os.environ["GRPO_MODEL_TOKEN"]

    assert HF_TOKEN, "HF_TOKEN is missing."

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        token=HF_TOKEN
    )

    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        token=HF_TOKEN,
        dtype=torch.float16,
        device_map={"": 0}
    )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj"
        ]
    )

    training_args = GRPOConfig(
        output_dir=str(arm_dir),

        max_steps=MAX_STEPS,
        learning_rate=protocol["learning_rate"],

        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,

        num_generations=GROUP_SIZE,
        max_completion_length=512,

        temperature=0.7,
        top_p=0.95,
        top_k=model.generation_config.top_k or 0,

        loss_type="grpo",
        scale_rewards="group",
        beta=0.0,

        fp16=True,
        bf16=False,
        tf32=False,

        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        optim="adamw_torch",
        max_grad_norm=1.0,

        use_vllm=False,
        remove_unused_columns=False,

        logging_steps=1,

        save_strategy="steps",
        save_steps=10,

        # Retain all checkpoints during this experiment.
        save_total_limit=None,

        save_only_model=False,
        ignore_data_skip=False,

        report_to="none",
        seed=SEED
    )

    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        reward_funcs=create_reward(
            reward_type,
            rollout_log
        ),
        train_dataset=prepare_dataset(),
        processing_class=tokenizer,
        peft_config=lora_config,
        callbacks=[
            PersistentCheckpointCallback(
                rollout_log
            )
        ]
    )

    for parameter in trainer.model.parameters():

        if parameter.requires_grad:
            parameter.data = parameter.data.float()

    trainer.model.print_trainable_parameters()

    atomic_json(
        arm_dir / "run_metadata.json",
        {
            "reward_type": reward_type,
            "seed": SEED,
            "environment": environment,
            "training_arguments": training_args.to_dict()
        }
    )

    torch.cuda.reset_peak_memory_stats()

    train_output = trainer.train(
        resume_from_checkpoint=(
            str(checkpoint) if checkpoint else None
        )
    )

    atomic_json(
        arm_dir / "latest_session_metrics.json",
        {
            "global_step": train_output.global_step,
            "metrics": train_output.metrics,
            "peak_gpu_memory_gb": (
                torch.cuda.max_memory_allocated() / 1024**3
            )
        }
    )

    if train_output.global_step < MAX_STEPS:

        checkpoint = find_latest_checkpoint(arm_dir)

        assert checkpoint is not None

        assert verify_checkpoint(checkpoint)

        print(
            "Training paused successfully at step",
            train_output.global_step
        )

        print("Checkpoint preserved locally and remotely.")

        return {
            "status": "paused",
            "global_step": train_output.global_step
        }

    final_checkpoint = (
        arm_dir / f"checkpoint-{MAX_STEPS}"
    )

    summary = finalize_experiment(
        arm_dir,
        final_checkpoint,
        reward_type
    )

    del trainer
    del model

    gc.collect()
    torch.cuda.empty_cache()

    return summary


# ============================================================
# 10. COMMAND-LINE ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reward",
        choices=["binary", "graded"],
        required=True
    )

    args = parser.parse_args()

    train_experiment(args.reward)
