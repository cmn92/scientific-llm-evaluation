import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def load_results(filename):

    with open(filename) as file:
        return json.load(file)


def analyze_groups(results, group_key):

    groups = defaultdict(list)

    for result in results:
        groups[result[group_key]].append(result)

    print(f"\nACCURACY BY {group_key.upper()}")
    print("-" * 65)

    print(
        f"{group_key:<35}"
        f"{'Correct':>10}"
        f"{'Total':>8}"
        f"{'Accuracy':>12}"
    )

    for group, records in groups.items():

        correct = sum(r["v3_correct"] for r in records)
        total = len(records)
        accuracy = correct / total

        print(
            f"{group:<35}"
            f"{correct:>10}"
            f"{total:>8}"
            f"{accuracy:>11.2%}"
        )


def analyze_verifiers(results):

    print("\nVERIFIER COMPARISON")
    print("-" * 40)

    for version in ["v1_correct", "v2_correct", "v3_correct"]:

        accuracy = mean(r[version] for r in results)

        print(f"{version}: {accuracy:.2%}")

    recovered_answers = [
        r for r in results
        if r["v3_correct"] and not r["v2_correct"]
    ]

    print(
        "\nAnswers accepted by V3 but rejected by V2:",
        len(recovered_answers)
    )

    for result in recovered_answers:

        print(
            f"{result['problem_id']}: "
            f"{result['extracted_answer']!r}"
        )


def inspect_failures(results):

    print("\nFAILURE ANALYSIS")
    print("-" * 40)

    failures = [
        r for r in results
        if not r["v3_correct"]
    ]

    format_errors = [
        r for r in failures
        if r["format_error"]
    ]

    other_failures = [
        r for r in failures
        if not r["format_error"]
    ]

    print(f"Total failures: {len(failures)}")
    print(f"Formatting failures: {len(format_errors)}")
    print(f"Other verification failures: {len(other_failures)}")

    print("\nFORMATTING FAILURES")

    for result in format_errors:

        print(f"\nProblem: {result['problem_id']}")
        print(f"Question: {result['question']}")
        print(f"Expected: {result['expected_answer']}")
        print(f"Raw response:\n{result['raw_response']}")


def main():

    filename = Path(
        "results/gemma3_1b_run_1.json"
    )

    results = load_results(filename)

    print(f"Model: {results[0]['model']}")
    print(f"Total questions: {len(results)}")

    analyze_groups(results, "category")
    analyze_groups(results, "topic")
    analyze_groups(results, "difficulty")

    analyze_verifiers(results)
    inspect_failures(results)


if __name__ == "__main__":
    main()