"""Summarize completed scientific benchmark runs without changing raw data."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def grouped_accuracy(records, key):
    groups = defaultdict(list)
    for r in records:
        groups[r[key]].append(r["v3_correct"])
    return {name: mean(values) for name, values in sorted(groups.items())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rescored", action="store_true",
                        help="Read only rescored runs; never mix score versions")
    args = parser.parse_args()
    root = Path("results")
    source = root / "rescored" if args.rescored else root
    dataset = json.loads(Path("data/scientific_problems.json").read_text())
    expected_ids = {p["id"] for p in dataset}
    if len(expected_ids) != len(dataset) or not expected_ids:
        raise ValueError("Dataset is empty or contains duplicate IDs")
    models = defaultdict(dict)
    for path in sorted(source.glob("*_run_*.json")):
        match = re.search(r"_run_([123])\.json$", path.name)
        if not match:
            continue
        run_id = int(match.group(1))
        records = json.loads(path.read_text())
        if (len(records) != len(expected_ids) or
                {r["problem_id"] for r in records} != expected_ids):
            print(f"Skipping incomplete or mismatched run: {path.name}")
            continue
        model = records[0]["model"]
        if any(r["model"] != model or int(r["run_id"]) != run_id for r in records):
            raise ValueError(f"Mixed model or run ID in {path}")
        if run_id in models[model]:
            raise ValueError(f"Duplicate run {run_id} for {model}")
        models[model][run_id] = records
    if not models:
        raise SystemExit(f"No completed formal runs in {source}")

    summaries = []
    for model, runs in sorted(models.items()):
        ids = sorted(runs)
        records = [r for i in ids for r in runs[i]]
        accuracies = [mean(r["v3_correct"] for r in runs[i]) for i in ids]
        failures = defaultdict(list)
        for r in records:
            failures[r["problem_id"]].append(r)
        summary = {
            "model": model,
            "runs": len(ids),
            "run_ids": ids,
            "total_responses": len(records),
            **{f"v{v}_accuracy": mean(r[f"v{v}_correct"] for r in records)
               for v in (1, 2, 3)},
            "accuracy_std": stdev(accuracies) if len(ids) > 1 else None,
            "run_accuracies": accuracies,
            "format_error_rate": mean(r["format_error"] for r in records),
            "mean_inference_time": mean(r["inference_time_seconds"] for r in records),
            "category_accuracy": grouped_accuracy(records, "category"),
            "difficulty_accuracy": grouped_accuracy(records, "difficulty"),
            "topic_accuracy": grouped_accuracy(records, "topic"),
            "persistent_failures": [
                {"problem_id": pid, "question": rows[0]["question"],
                 "category": rows[0]["category"], "topic": rows[0]["topic"],
                 "difficulty": rows[0]["difficulty"],
                 "expected_answer": rows[0]["expected_answer"],
                 "expected_unit": rows[0]["expected_unit"], "attempts": len(rows)}
                for pid, rows in sorted(failures.items())
                if len(rows) == len(ids) and not any(r["v3_correct"] for r in rows)
            ],
        }
        if len(ids) != 3:
            print(f"Warning: {model} has {len(ids)}/3 formal runs.")
        summaries.append(summary)

    summaries.sort(key=lambda s: s["v3_accuracy"], reverse=True)
    output = root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    filename = output / ("model_summary_rescored.json" if args.rescored else "model_summary.json")
    filename.write_text(json.dumps(summaries, indent=2) + "\n")
    print("\nCROSS-MODEL COMPARISON (" + ("rescored" if args.rescored else "as recorded") + ")")
    print(f"{'Model':<35} {'Runs':>4} {'V1':>9} {'V2':>9} {'V3':>9} {'SD (pp)':>9}")
    for s in summaries:
        sd = f"{100*s['accuracy_std']:.2f}" if s['accuracy_std'] is not None else "N/A"
        print(f"{s['model']:<35} {s['runs']:>4} {s['v1_accuracy']:>9.2%} "
              f"{s['v2_accuracy']:>9.2%} {s['v3_accuracy']:>9.2%} {sd:>9}")
    print(f"Formal responses: {sum(s['total_responses'] for s in summaries)}")
    print(f"Saved: {filename}")


if __name__ == "__main__":
    main()
