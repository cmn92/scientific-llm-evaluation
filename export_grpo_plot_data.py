import json
import hashlib
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT / "results" / "controlled_grpo_evidence"
)

OUTPUT = (
    ROOT / "data" / "plot_inputs" / "controlled_grpo"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

ARMS = ["binary", "graded"]

MODELS = ["base", "binary", "graded"]

SPLITS = ["validation", "fresh_test"]

manifest = {}


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(relative_path, data):

    path = OUTPUT / relative_path

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    manifest[str(relative_path)] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    print(f"Exported: {relative_path}")


# ============================================================
# 1. VERIFY RESEARCH AUDITS
# ============================================================

audit = read_json(
    SOURCE / "independent_statistical_audit.json"
)

rescore = read_json(
    SOURCE / "independent_reward_rescore.json"
)

assert audit["archive_integrity"]

assert audit["dataset_fingerprints_verified"]

assert rescore["mismatch_count"] == 0

assert rescore["total_responses_rescored"] == 2200

assert rescore["training_sequence_matches"] == 800

print("Research verification: PASS")


# ============================================================
# 2. EXPORT TRAINING SUMMARY
# ============================================================

training = audit["training_results"]

save_json(
    "independent_statistical_audit.json",
    {
        "training_results": training,
        "statistical_comparisons":
            audit["statistical_comparisons"],
        "primary_outcome": audit["primary_outcome"]
    }
)

save_json(
    "independent_reward_rescore.json",
    {
        "mismatch_count": rescore["mismatch_count"],
        "total_responses_rescored":
            rescore["total_responses_rescored"],
        "training_sequence_matches":
            rescore["training_sequence_matches"]
    }
)


# ============================================================
# 3. EXPORT NUMERICAL TRAINING RECORDS
# ============================================================

total_rollouts = 0

for arm in ARMS:

    records = read_json(
        SOURCE / "training" / arm
        / "rollouts_snapshot.json"
    )

    assert len(records) == 800

    numerical_records = []

    for index, record in enumerate(records):

        group_index = index // 4

        numerical_records.append({
            "problem_id": f"group_{group_index:03d}",
            "binary_reward":
                float(record["binary_reward"]),
            "assigned_reward":
                float(record["assigned_reward"])
        })

    assert sum(
        r["binary_reward"]
        for r in numerical_records
    ) == training[arm]["strict_correct"]

    for start in range(0, 800, 4):

        original_group = records[start:start + 4]

        assert len({
            r["problem_id"]
            for r in original_group
        }) == 1

    save_json(
        Path("training") / arm
        / "rollouts_snapshot.json",
        numerical_records
    )

    total_rollouts += len(numerical_records)


# ============================================================
# 4. EXPORT EVALUATION DATA
# ============================================================

total_evaluations = 0

for split in SPLITS:

    for model in MODELS:

        result = read_json(
            SOURCE / "evaluation"
            / f"{model}_{split}.json"
        )

        records = result["records"]

        assert len(records) == 100

        numerical_records = [
            {
                "topic": record["topic"],
                "correct": bool(record["correct"])
            }
            for record in records
        ]

        correct = sum(
            r["correct"]
            for r in numerical_records
        )

        accuracy = correct / len(numerical_records)

        assert accuracy == result["summary"]["accuracy"]

        save_json(
            Path("evaluation") / f"{model}_{split}.json",
            {
                "summary": {
                    "questions": len(records),
                    "correct": correct,
                    "accuracy": accuracy
                },
                "records": numerical_records
            }
        )

        total_evaluations += len(records)


# ============================================================
# 5. VERIFY EXPORTED DATA
# ============================================================

assert total_rollouts == 1600

assert total_evaluations == 600

assert len(manifest) == 10

for relative_path, expected_hash in manifest.items():

    actual_hash = hashlib.sha256(
        (OUTPUT / relative_path).read_bytes()
    ).hexdigest()

    assert actual_hash == expected_hash


# ============================================================
# 6. SAVE REPRODUCIBILITY MANIFEST
# ============================================================

manifest_path = OUTPUT / "manifest.json"

manifest_path.write_text(
    json.dumps(
        {
            "description": (
                "Derived numerical data for reproducing "
                "the controlled GRPO research figures."
            ),
            "training_completions": total_rollouts,
            "evaluation_responses": total_evaluations,
            "raw_model_responses_included": False,
            "question_text_included": False,
            "checkpoints_included": False,
            "file_hashes": manifest
        },
        indent=2
    ) + "\n"
)

size = sum(
    path.stat().st_size
    for path in OUTPUT.rglob("*")
    if path.is_file()
)

print("\nREPRODUCIBLE PLOTTING DATA")
print("=" * 65)

print("Training records:", total_rollouts)
print("Evaluation records:", total_evaluations)
print("Verified data files:", len(manifest))
print("Raw model responses included: NO")
print("Question text included: NO")
print("File fingerprints: PASS")
print("Total size:", round(size / 1024, 2), "KB")
print("Output directory:", OUTPUT)

print("\nPLOTTING DATA EXPORT COMPLETE")