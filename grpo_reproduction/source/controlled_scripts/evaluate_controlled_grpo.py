
import sys
import os
import gc
import json
import math
import hashlib
import zipfile
import statistics

from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    set_seed
)

from peft import PeftModel

from huggingface_hub import (
    HfApi,
    hf_hub_download
)

# ============================================================
# 1. INITIALIZE PROJECT
# ============================================================

ROOT = Path(
    "/kaggle/working/Scientific_GRPO_Research"
)

PROJECT = ROOT / "source" / "project"

SCRIPT_DIR = ROOT / "source" / "controlled_scripts"

CONTROLLED_DIR = (
    ROOT / "experiments" / "controlled_grpo"
)

RESULT_DIR = CONTROLLED_DIR / "final_evaluation"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "frozen" / "heldout_v1"))
sys.path.insert(0, str(SCRIPT_DIR))

from answer_extractor import evaluate_response
from reward_v2 import evaluate_reward
from recovered_prompt import build_prompt

HF_TOKEN = os.environ["GRPO_MODEL_TOKEN"]
HF_BACKUP_TOKEN = os.environ["GRPO_BACKUP_TOKEN"]

api = HfApi(token=HF_BACKUP_TOKEN)

BACKUP_REPO = (
    api.whoami()["name"]
    + "/scientific-grpo-checkpoints"
)

assert api.repo_info(BACKUP_REPO).private

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1

print("GPU:", torch.cuda.get_device_name(0))

def fingerprint(data):

    return hashlib.sha256(
        json.dumps(data, sort_keys=True).encode("utf-8")
    ).hexdigest()


def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def save_json(path, data):

    path = Path(path)

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=4, allow_nan=False)
    )

    temporary.replace(path)


def backup_file(path):

    path = Path(path)

    remote_name = f"final_evaluation/{path.name}"

    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=remote_name,
        repo_id=BACKUP_REPO,
        repo_type="model",
        commit_message=f"Preserve {path.name}"
    )

    assert api.file_exists(
        repo_id=BACKUP_REPO,
        filename=remote_name,
        repo_type="model"
    )

    print("Remote backup complete:", remote_name)


# ============================================================
# 2. VERIFY FROZEN DATASETS AND PROTOCOL
# ============================================================

protocol = json.loads(
    (CONTROLLED_DIR / "protocol.json").read_text()
)

MODEL_ID = protocol["model"]
REVISION = protocol["revision"]

DATA_DIR = PROJECT / "data" / "grpo_v1"

train_data = json.loads(
    (DATA_DIR / "train.json").read_text()
)

validation_data = json.loads(
    (DATA_DIR / "validation.json").read_text()
)

fresh_test_path = CONTROLLED_DIR / "fresh_test.json"

fresh_test_data = json.loads(
    fresh_test_path.read_text()
)

assert fingerprint(train_data) == (
    protocol["dataset_fingerprints"]["train"]
)

assert fingerprint(validation_data) == (
    protocol["dataset_fingerprints"]["validation"]
)

assert file_hash(fresh_test_path) == (
    protocol["dataset_fingerprints"]["fresh_test_file"]
)

assert file_hash(fresh_test_path) == (
    "4c7f5363e5e5333e6ba93f39e7752622"
    "bb62a851005d1cb66defbb203104ad2b"
)

assert len(validation_data) == 100
assert len(fresh_test_data) == 100

print("Frozen protocol and datasets: PASS")

# ============================================================
# 3. DOCUMENT NUMERICAL STABILITY BEFORE EVALUATION
# ============================================================

diagnostic_path = (
    CONTROLLED_DIR
    / "graded_numerical_stability_diagnostics.json"
)

assert diagnostic_path.exists(), (
    "Run the numerical stability diagnostic first."
)

diagnostics = json.loads(
    diagnostic_path.read_text()
)

assert diagnostics["nonfinite_adapter_values"] == 0
assert diagnostics["nonfinite_optimizer_values"] == 0

assert diagnostics[
    "nonfinite_gradient_step_numbers"
] == [62]

stability_decision = {
    "decision": "Retain both final checkpoints for evaluation",
    "original_stability_criterion_passed": False,
    "graded_nonfinite_gradient_steps": [62],
    "nonfinite_final_adapter_values": 0,
    "nonfinite_final_optimizer_values": 0,
    "interpretation": (
        "Evidence consistent with an isolated FP16 overflow "
        "and skipped optimizer update. Exact cause unconfirmed."
    ),
    "checkpoint_selection_changed": False,
    "evaluation_metric_changed": False,
    "test_dataset_changed": False,
    "evaluation_status": (
        "As-trained exploratory comparison with "
        "documented numerical stability deviation."
    ),
    "recorded_at": datetime.now(timezone.utc).isoformat()
}

decision_path = RESULT_DIR / "stability_decision.json"

if not decision_path.exists():

    save_json(decision_path, stability_decision)

backup_file(decision_path)
backup_file(diagnostic_path)

print("Numerical stability deviation documented.")

# ============================================================
# 4. RESTORE AND VERIFY FINAL TRAINED ADAPTERS
# ============================================================

def restore_adapter(reward_type):

    remote_filename = (
        f"{reward_type}_seed_42/checkpoint-200.zip"
    )

    archive_path = hf_hub_download(
        repo_id=BACKUP_REPO,
        filename=remote_filename,
        repo_type="model",
        token=HF_BACKUP_TOKEN
    )

    adapter_dir = (
        RESULT_DIR
        / "adapters"
        / reward_type
    )

    adapter_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path) as z:

        assert z.testzip() is None

        marker = json.loads(
            z.read("complete.json")
        )

        assert marker["step"] == 200
        assert marker["rollouts"] == 800

        for filename, expected_hash in (
            marker["file_hashes"].items()
        ):

            actual_hash = hashlib.sha256(
                z.read(filename)
            ).hexdigest()

            assert actual_hash == expected_hash, filename

        for filename in [
            "adapter_config.json",
            "adapter_model.safetensors"
        ]:

            (adapter_dir / filename).write_bytes(
                z.read(filename)
            )

    print(
        reward_type.upper(),
        "final adapter verified."
    )

    return adapter_dir


adapter_paths = {
    "binary": restore_adapter("binary"),
    "graded": restore_adapter("graded")
}

# ============================================================
# 5. LOAD ORIGINAL TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    token=HF_TOKEN
)

tokenizer.padding_side = "left"

# ============================================================
# 6. IDENTICAL EVALUATION FUNCTION FOR ALL MODELS
# ============================================================

def evaluate_model(
    model,
    dataset,
    model_name,
    split_name,
    batch_size=4
):

    output_path = (
        RESULT_DIR
        / f"{model_name}_{split_name}.json"
    )

    model.eval()

    set_seed(42)

    records = []

    print("\n" + "=" * 65)
    print("MODEL:", model_name.upper())
    print("DATASET:", split_name.upper())
    print("=" * 65)

    for start in range(
        0,
        len(dataset),
        batch_size
    ):

        batch = dataset[
            start:start + batch_size
        ]

        prompts = [

            tokenizer.apply_chat_template(
                [{
                    "role": "user",
                    "content": build_prompt(
                        p["question"]
                    )
                }],
                tokenize=False,
                add_generation_prompt=True
            )

            for p in batch
        ]

        inputs = tokenizer(
            prompts,
            padding=True,
            return_tensors="pt",
            add_special_tokens=False
        ).to(model.device)

        with torch.inference_mode():

            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )

        completions = outputs[
            :, inputs["input_ids"].shape[1]:
        ]

        responses = tokenizer.batch_decode(
            completions,
            skip_special_tokens=True
        )

        for problem, response in zip(
            batch,
            responses
        ):

            evaluation = evaluate_reward(
                response,
                problem,
                evaluate_response
            )

            records.append({
                "problem_id": problem["id"],
                "topic": problem["topic"],
                "question": problem["question"],
                "expected_answer": problem["answer"],
                "expected_unit": problem["unit"],
                "raw_response": response,
                **evaluation
            })

        accuracy = sum(
            r["correct"] for r in records
        ) / len(records)

        print(
            f"Evaluated: {len(records)}/{len(dataset)}"
            f" | Accuracy: {accuracy:.2%}",
            flush=True
        )

    assert len(records) == len(dataset)

    assert [
        r["problem_id"] for r in records
    ] == [
        p["id"] for p in dataset
    ]

    summary = {
        "model_name": model_name,
        "base_model": MODEL_ID,
        "revision": REVISION,
        "dataset": split_name,
        "dataset_fingerprint": fingerprint(dataset),
        "adapter_sha256": (
            file_hash(
                adapter_paths[model_name]
                / "adapter_model.safetensors"
            )
            if model_name in adapter_paths
            else None
        ),
        "decoding": "greedy",
        "max_new_tokens": 512,
        "batch_size": batch_size,
        "questions": len(records),
        "correct": sum(
            r["correct"] for r in records
        ),
        "accuracy": sum(
            r["correct"] for r in records
        ) / len(records),
        "format_errors": sum(
            r["format_error"] for r in records
        )
    }

    save_json(
        output_path,
        {
            "summary": summary,
            "records": records
        }
    )

    backup_file(output_path)

    print("\nEVALUATION SUMMARY")

    for key, value in summary.items():
        print(f"{key}: {value}")

    return {
        "summary": summary,
        "records": records
    }

# ============================================================
# 7. RESTORE COMPLETED EVALUATIONS IF INTERRUPTED
# ============================================================

def recover_evaluation(
    model_name,
    split_name,
    dataset
):

    filename = f"{model_name}_{split_name}.json"

    remote_filename = f"final_evaluation/{filename}"

    local_path = RESULT_DIR / filename

    if api.file_exists(
        repo_id=BACKUP_REPO,
        filename=remote_filename,
        repo_type="model"
    ):

        path = hf_hub_download(
            repo_id=BACKUP_REPO,
            filename=remote_filename,
            repo_type="model",
            token=HF_BACKUP_TOKEN,
            force_download=True
        )

        recovered = json.loads(
            Path(path).read_text()
        )

    elif local_path.exists():

        recovered = json.loads(
            local_path.read_text()
        )

    else:

        return None

    summary = recovered["summary"]
    records = recovered["records"]

    assert summary["model_name"] == model_name
    assert summary["dataset"] == split_name
    assert summary["base_model"] == MODEL_ID
    assert summary["revision"] == REVISION

    assert summary["dataset_fingerprint"] == (
        fingerprint(dataset)
    )

    assert summary["decoding"] == "greedy"
    assert summary["max_new_tokens"] == 512
    assert summary["batch_size"] == 4

    expected_adapter_hash = (
        file_hash(
            adapter_paths[model_name]
            / "adapter_model.safetensors"
        )
        if model_name in adapter_paths
        else None
    )

    assert summary["adapter_sha256"] == (
        expected_adapter_hash
    )

    assert len(records) == len(dataset)

    assert [
        r["problem_id"] for r in records
    ] == [
        p["id"] for p in dataset
    ]

    assert summary["correct"] == sum(
        r["correct"] for r in records
    )

    assert summary["accuracy"] == (
        summary["correct"] / len(records)
    )

    save_json(local_path, recovered)
    backup_file(local_path)

    print("Recovered completed evaluation:", filename)

    return recovered

# ============================================================
# 8. EVALUATE ALL THREE MODELS
# ============================================================

all_results = {}

datasets = {
    "validation": validation_data,
    "fresh_test": fresh_test_data
}

for model_name in [
    "base",
    "binary",
    "graded"
]:

    all_results[model_name] = {}

    pending_splits = []

    for split_name, dataset in datasets.items():

        recovered = recover_evaluation(
            model_name,
            split_name,
            dataset
        )

        if recovered is not None:

            all_results[model_name][split_name] = recovered

        else:

            pending_splits.append(split_name)

    if not pending_splits:
        continue

    gc.collect()
    torch.cuda.empty_cache()

    set_seed(42)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        token=HF_TOKEN,
        dtype=torch.float16,
        device_map={"": 0}
    )

    if model_name != "base":

        model = PeftModel.from_pretrained(
            model,
            str(adapter_paths[model_name]),
            is_trainable=False
        )

    model.eval()

    for split_name in pending_splits:

        all_results[model_name][split_name] = (
            evaluate_model(
                model=model,
                dataset=datasets[split_name],
                model_name=model_name,
                split_name=split_name
            )
        )

    del model

    gc.collect()
    torch.cuda.empty_cache()

# ============================================================
# 9. OVERALL ACCURACY COMPARISON
# ============================================================

print("\n" + "=" * 75)
print("FINAL CONTROLLED GRPO EVALUATION")
print("=" * 75)

print(
    f"{'Model':20}"
    f"{'Validation':>15}"
    f"{'Fresh test':>15}"
    f"{'Val. errors':>12}"
    f"{'Test errors':>12}"
)

for model_name, results in all_results.items():

    val = results["validation"]["summary"]
    test = results["fresh_test"]["summary"]

    print(
        f"{model_name:20}"
        f"{val['accuracy']:>15.2%}"
        f"{test['accuracy']:>15.2%}"
        f"{val['format_errors']:>12}"
        f"{test['format_errors']:>12}"
    )

# ============================================================
# 10. PAIRED QUESTION-LEVEL COMPARISONS
# ============================================================

def paired_comparison(first, second):

    before = {
        r["problem_id"]: r
        for r in first["records"]
    }

    after = {
        r["problem_id"]: r
        for r in second["records"]
    }

    assert before.keys() == after.keys()

    improved = sum(
        not before[k]["correct"]
        and after[k]["correct"]
        for k in before
    )

    regressed = sum(
        before[k]["correct"]
        and not after[k]["correct"]
        for k in before
    )

    n = improved + regressed

    p_value = (
        1.0 if n == 0 else min(
            1.0,
            2 * sum(
                math.comb(n, k)
                for k in range(
                    min(improved, regressed) + 1
                )
            ) / 2**n
        )
    )

    return {
        "questions": len(before),

        "before_accuracy":
            first["summary"]["accuracy"],

        "after_accuracy":
            second["summary"]["accuracy"],

        "incorrect_to_correct": improved,

        "correct_to_incorrect": regressed,

        "improvement_pp": (
            improved - regressed
        ) / len(before) * 100,

        "mcnemar_exact_p": p_value
    }


paired_results = {}

for split_name in datasets:

    print("\nPAIRED COMPARISONS:", split_name.upper())
    print("=" * 65)

    for first_name, second_name in [
        ("base", "binary"),
        ("base", "graded"),
        ("binary", "graded")
    ]:

        result = paired_comparison(
            all_results[first_name][split_name],
            all_results[second_name][split_name]
        )

        key = (
            f"{split_name}_"
            f"{first_name}_vs_{second_name}"
        )

        paired_results[key] = result

        print(
            f"{first_name} -> {second_name} | "
            f"Change: {result['improvement_pp']:+.2f} pp | "
            f"Improved: {result['incorrect_to_correct']} | "
            f"Regressed: {result['correct_to_incorrect']} | "
            f"p={result['mcnemar_exact_p']:.6f}"
        )

# ============================================================
# 11. TOPIC-LEVEL COMPARISON
# ============================================================

topic_results = {}

for split_name in datasets:

    print("\nTOPIC ACCURACY:", split_name.upper())
    print("=" * 75)

    print(
        f"{'Topic':38}"
        f"{'Base':>10}"
        f"{'Binary':>10}"
        f"{'Graded':>10}"
    )

    by_model = {}

    for model_name in all_results:

        groups = defaultdict(list)

        for record in (
            all_results[model_name]
            [split_name]["records"]
        ):

            groups[record["topic"]].append(
                int(record["correct"])
            )

        by_model[model_name] = groups

    topic_results[split_name] = []

    for topic in sorted(by_model["base"]):

        row = {
            "topic": topic,
            "questions": len(
                by_model["base"][topic]
            )
        }

        for model_name in all_results:

            row[model_name] = statistics.mean(
                by_model[model_name][topic]
            )

        topic_results[split_name].append(row)

        print(
            f"{topic:38}"
            f"{row['base']:>10.1%}"
            f"{row['binary']:>10.1%}"
            f"{row['graded']:>10.1%}"
        )

# ============================================================
# 12. SAVE FINAL RESEARCH RESULTS
# ============================================================

final_results = {

    "experiment": (
        "Controlled binary versus graded scientific GRPO"
    ),

    "primary_comparison": (
        "fresh_test_binary_vs_graded"
    ),

    "numerical_stability_deviation": stability_decision,

    "training_diagnostics": diagnostics,

    "evaluation_summaries": {
        model_name: {
            split_name: result["summary"]
            for split_name, result in results.items()
        }
        for model_name, results in all_results.items()
    },

    "paired_comparisons": paired_results,

    "topic_comparisons": topic_results,

    "limitations": [
        "Single training seed per reward condition.",
        "Correlated questions within problem templates.",
        "One nonfinite gradient in graded training.",
        "Exact equivalence to uninterrupted training unverified.",
        "Numerical proximity does not verify reasoning steps."
    ]
}

final_path = RESULT_DIR / "final_research_results.json"

save_json(final_path, final_results)

backup_file(final_path)

print("\n" + "=" * 75)
print("PRIMARY EXPERIMENTAL OUTCOME")
print("=" * 75)

primary = paired_results[
    "fresh_test_binary_vs_graded"
]

print("Binary accuracy:",
      f"{primary['before_accuracy']:.2%}")

print("Graded accuracy:",
      f"{primary['after_accuracy']:.2%}")

print("Graded improvement:",
      f"{primary['improvement_pp']:+.2f} pp")

print("Exact McNemar p-value:",
      f"{primary['mcnemar_exact_p']:.6f}")

print("\nAll evaluation artifacts saved and backed up.")
print("FINAL COMPARATIVE EVALUATION COMPLETE")
