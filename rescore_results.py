"""Rescore formal runs with versioned references, preserving original JSON files."""
import json
from pathlib import Path

from answer_extractor import evaluate_response
from verifier import verify_exact, verify_numeric

# Independently derived: 37 * (1/2)**(8/2) = 2.3125 g.
# The question does not specify a tie-breaking rounding convention.
REFERENCE_CORRECTIONS = {
    "scientific_reasoning_008": {
        "original_answer": 2.312,
        "answer": 2.3125,
        "unit": "g",
        "tolerance": 0.0005,
        "reason": "Exact half-life value; accept both valid nearest-thousandth ties."
    }
}


def rescore_file(filename, expected_ids):
    results = json.loads(filename.read_text())
    if (len(results) != len(expected_ids) or
            {r["problem_id"] for r in results} != expected_ids):
        raise ValueError(f"Incomplete or mismatched formal run: {filename}")
    old_correct = sum(r["v3_correct"] for r in results)
    gains = losses = 0
    for r in results:
        original = r["expected_answer"]
        reference = original
        correction = REFERENCE_CORRECTIONS.get(r["problem_id"])
        if correction:
            if (float(original) != correction["original_answer"] or
                    r["expected_unit"] != correction["unit"] or
                    float(r["tolerance"]) != correction["tolerance"]):
                raise ValueError(f"Unexpected original reference: {r['problem_id']}")
            reference = correction["answer"]
        problem = {
            "answer": reference,
            "unit": r["expected_unit"],
            "tolerance": r["tolerance"]
        }
        evaluation = evaluate_response(r["raw_response"], problem)
        extracted = evaluation["extracted_answer"]
        previous = bool(r["v3_correct"])
        current = bool(evaluation["correct"])
        if previous != current:
            gains += int(current)
            losses += int(not current)
            print(f"  {r['problem_id']}: {previous} -> {current} | {extracted!r}")
        r["original_v3_correct"] = previous
        r["scoring_reference_answer"] = reference
        r["reference_correction"] = correction["reason"] if correction else None
        r["extracted_answer"] = extracted
        r["v3_correct"] = current
        r["reward"] = evaluation["reward"]
        r["format_error"] = evaluation["format_error"]
        # V1 remains exact matching against the original canonical string.
        # V2 and V3 use the corrected numerical reference when applicable.
        r["v1_correct"] = extracted is not None and verify_exact(extracted, original)
        r["v2_correct"] = extracted is not None and verify_numeric(
            extracted, reference, r["tolerance"])
        r["extractor_version"] = "v2_reasoning_aware"
        r["verifier_version"] = "v3.1_unit_aliases_decimal_boundary"
        r["reference_version"] = "v2_exact_rounding_reference"
    new_correct = sum(r["v3_correct"] for r in results)
    output_dir = Path("results/rescored")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / filename.name
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2) + "\n")
    tmp.replace(output)
    print(f"{old_correct}/{len(results)} -> {new_correct}/{len(results)} | "
          f"Gains: {gains} | Losses: {losses}")
    return len(results), old_correct, new_correct, gains, losses


def main():
    dataset = json.loads(Path("data/scientific_problems.json").read_text())
    expected_ids = {p["id"] for p in dataset}
    if len(dataset) != 100 or len(expected_ids) != 100:
        raise ValueError("Expected the original 100-question dataset")
    files = sorted(Path("results").glob("*_run_[123].json"))
    if not files:
        raise SystemExit("No formal runs found")
    totals = [0] * 5
    for filename in files:
        print(f"\n{filename.name}")
        totals = [a + b for a, b in zip(totals, rescore_file(filename, expected_ids))]
    n, old, new, gains, losses = totals
    print(f"\nFormal responses rescored: {n} in {len(files)} runs")
    print(f"Original V3: {old}/{n} ({old/n:.2%})")
    print(f"Updated V3: {new}/{n} ({new/n:.2%})")
    print(f"Gains: {gains}; losses: {losses}")
    if n != 1200:
        print("Warning: expected 1,200 formal responses for the four-model benchmark.")
    print("Original results unchanged. Updated copies: results/rescored/")


if __name__ == "__main__":
    main()
