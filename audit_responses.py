import csv
import json
import random

from pathlib import Path
from collections import defaultdict

random.seed(2026)

RESULTS_DIR = Path("results/rescored")
OUTPUT_DIR = Path("results/audit")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

models = defaultdict(list)

for filename in sorted(RESULTS_DIR.glob("*_run_*.json")):

    with open(filename) as f:
        records = json.load(f)

    if len(records) != 100:
        continue

    if records[0]["run_id"] not in [1, 2, 3]:
        continue

    models[records[0]["model"]].extend(records)

if len(models) != 4:
    raise ValueError("Expected four completed models.")

if any(len(records) != 300 for records in models.values()):
    raise ValueError("Expected 300 responses per model.")

sample = []

for model, records in sorted(models.items()):

    selected = random.sample(records, 25)
    sample.extend(selected)

random.shuffle(sample)

fields = [
    "audit_id",
    "problem_id",
    "question",
    "expected_answer",
    "expected_unit",
    "raw_response",
    "human_correct",
    "failure_type",
    "notes"
]

audit_path = OUTPUT_DIR / "manual_audit.csv"
key_path = OUTPUT_DIR / "audit_key.json"

if audit_path.exists() or key_path.exists():
    raise FileExistsError(
        "Audit already exists. Preserve existing annotations."
    )

answer_key = []

with open(audit_path, "w", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for i, record in enumerate(sample, start=1):

        audit_id = f"AUDIT_{i:03d}"

        writer.writerow({
            "audit_id": audit_id,
            "problem_id": record["problem_id"],
            "question": record["question"],
            "expected_answer": record["expected_answer"],
            "expected_unit": record["expected_unit"],
            "raw_response": record["raw_response"],
            "human_correct": "",
            "failure_type": "",
            "notes": ""
        })

        answer_key.append({
            "audit_id": audit_id,
            "model": record["model"],
            "run_id": record["run_id"],
            "problem_id": record["problem_id"],
            "v1_correct": record["v1_correct"],
            "v2_correct": record["v2_correct"],
            "v3_correct": record["v3_correct"],
            "format_error": record["format_error"]
        })

with open(key_path, "w") as f:
    json.dump(answer_key, f, indent=4)

print(f"Audit responses: {len(sample)}")
print(f"Models represented: {len(models)}")
print(f"Audit file: {audit_path}")
print(f"Hidden answer key: {key_path}")