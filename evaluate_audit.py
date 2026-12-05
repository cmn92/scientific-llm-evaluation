import csv
import json
from pathlib import Path

AUDIT_DIR = Path("results/audit")


def safe_divide(a, b):
    return a / b if b else None


def calculate_metrics(records, verifier):

    tp = fp = tn = fn = 0

    for r in records:

        actual = r["reference_correct"]
        predicted = r[verifier]

        if actual and predicted:
            tp += 1
        elif not actual and predicted:
            fp += 1
        elif actual and not predicted:
            fn += 1
        else:
            tn += 1

    return {
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "f1": safe_divide(2 * tp, 2 * tp + fp + fn),
        "specificity": safe_divide(tn, tn + fp),
        "false_positive_rate": safe_divide(fp, fp + tn),
        "false_negative_rate": safe_divide(fn, fn + tp),
        "agreement": safe_divide(tp + tn, len(records))
    }


def load_audit():

    with open(AUDIT_DIR / "manual_audit_annotated.csv") as f:
        annotations = list(csv.DictReader(f))

    with open(AUDIT_DIR / "audit_key.json") as f:
        key = json.load(f)

    key_lookup = {r["audit_id"]: r for r in key}

    if len(key_lookup) != len(key):
        raise ValueError("Duplicate IDs in audit key.")

    annotation_ids = [r["audit_id"] for r in annotations]

    if len(set(annotation_ids)) != len(annotation_ids):
        raise ValueError("Duplicate annotation IDs.")

    if set(annotation_ids) != set(key_lookup):
        raise ValueError("Audit IDs do not match.")

    records = []
    excluded = 0

    for annotation in annotations:

        label = annotation["human_correct"].strip().lower()

        if label == "uncertain":
            excluded += 1
            continue

        if label not in ["0", "1"]:
            raise ValueError(
                f"Invalid label: {annotation['audit_id']}"
            )

        original = key_lookup[annotation["audit_id"]]

        if annotation["problem_id"] != original["problem_id"]:
            raise ValueError("Problem ID mismatch.")

        records.append({
            **annotation,
            **original,
            "reference_correct": label == "1"
        })

    print(f"Audit responses evaluated: {len(records)}")
    print(f"Uncertain responses excluded: {excluded}")

    return records


def main():

    records = load_audit()

    verifiers = {
        "V1 Exact": "v1_correct",
        "V2 Numeric": "v2_correct",
        "V3.1 Scientific": "v3_correct"
    }

    summary = {}
    disagreements = []

    print("\nVERIFIER RELIABILITY")
    print("=" * 65)

    for name, field in verifiers.items():

        metrics = calculate_metrics(records, field)
        summary[name] = metrics

        print(f"\n{name}")
        print("-" * 40)

        for metric, value in metrics.items():

            if value is None:
                print(f"{metric:<25} N/A")
            elif isinstance(value, int):
                print(f"{metric:<25} {value}")
            else:
                print(f"{metric:<25} {value:.2%}")

        for r in records:

            if r[field] != r["reference_correct"]:

                disagreements.append({
                    "verifier": name,
                    "audit_id": r["audit_id"],
                    "model": r["model"],
                    "problem_id": r["problem_id"],
                    "error": (
                        "false_positive"
                        if r[field]
                        else "false_negative"
                    ),
                    "question": r["question"],
                    "raw_response": r["raw_response"],
                    "failure_type": r["failure_type"],
                    "notes": r["notes"]
                })

    with open(AUDIT_DIR / "verifier_metrics.json", "w") as f:
        json.dump(summary, f, indent=4)

    with open(AUDIT_DIR / "verifier_disagreements.json", "w") as f:
        json.dump(disagreements, f, indent=4)

    print("\nV3.1 SCIENTIFIC VERIFIER DISAGREEMENTS")
    print("=" * 65)

    scientific_errors = [
        r for r in disagreements
        if r["verifier"] == "V3.1 Scientific"
    ]

    if not scientific_errors:
        print("No disagreements in the audited sample.")

    for r in scientific_errors:

        print(f"\nAudit ID: {r['audit_id']}")
        print(f"Model: {r['model']}")
        print(f"Error: {r['error']}")
        print(f"Question: {r['question']}")
        print(f"Notes: {r['notes']}")

    print("\nAudit analysis saved to results/audit/")


if __name__ == "__main__":
    main()