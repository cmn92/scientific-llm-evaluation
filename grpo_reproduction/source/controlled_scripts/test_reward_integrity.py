import math

test_problems = {
    "positive": {
        "answer": 100.0,
        "unit": "m",
        "tolerance": 0.0005
    },
    "negative": {
        "answer": -100.0,
        "unit": "N",
        "tolerance": 0.0005
    },
    "zero": {
        "answer": 0.0,
        "unit": "m",
        "tolerance": 0.0005
    },
    "dimensionless": {
        "answer": 100.0,
        "unit": "dimensionless",
        "tolerance": 0.0005
    }
}

integrity_cases = [
    ("positive", "100 m", 1.0),
    ("positive", "101 m", 0.5),
    ("positive", "101.001 m", 0.25),
    ("positive", "105 m", 0.25),
    ("positive", "105.001 m", 0.1),
    ("positive", "110 m", 0.1),
    ("positive", "110.001 m", 0.0),
    ("positive", "99 m", 0.5),
    ("positive", "95 m", 0.25),
    ("positive", "90 m", 0.1),
    ("positive", "89 m", 0.0),
    ("positive", "10100 cm", 0.5),
    ("positive", "10300 cm", 0.25),
    ("positive", "10800 cm", 0.1),
    ("positive", "100 kg", 0.0),
    ("positive", "101 kg", 0.0),
    ("positive", "NaN", 0.0),
    ("positive", "Infinity", 0.0),
    ("positive", "-100 m", 0.0),
    ("negative", "-100 N", 1.0),
    ("negative", "-100.5 N", 0.5),
    ("negative", "-104 N", 0.25),
    ("negative", "-108 N", 0.1),
    ("negative", "100 N", 0.0),
    ("zero", "0 m", 1.0),
    ("zero", "0.001 m", 0.0),
    ("zero", "0 kg", 0.0),
    ("dimensionless", "100", 1.0),
    ("dimensionless", "100.5", 0.5)
]

results = []

for problem_name, answer, expected in integrity_cases:

    problem = test_problems[problem_name]
    response = "FINAL_ANSWER: " + answer

    actual = graded_scientific_reward(
        response,
        problem
    )

    results.append({
        "problem": problem_name,
        "response": response,
        "expected": expected,
        "actual": actual,
        "passed": actual == expected
    })

adversarial_cases = [
    "The answer is 100 m.",
    "FINAL_ANSWER: 500 m\nFINAL_ANSWER: 100 m",
    "FINAL_ANSWER: 500 m\n</think>\nFINAL_ANSWER: 100 m",
    "<think>hidden reasoning</think>\nFINAL_ANSWER: 100 m",
    "FINAL_ANSWER: 100 m\nAdditional explanation.",
    "FINAL_ANSWER:"
]

for response in adversarial_cases:

    actual = graded_scientific_reward(
        response,
        test_problems["positive"]
    )

    results.append({
        "problem": "adversarial",
        "response": response,
        "expected": 0.0,
        "actual": actual,
        "passed": actual == 0.0
    })

failures = [
    r for r in results
    if not r["passed"]
]

print("EXTENDED REWARD INTEGRITY TESTS")
print("=" * 60)

print("Total tests:", len(results))
print("Passed:", len(results) - len(failures))
print("Failed:", len(failures))

for failure in failures:
    print(failure)

assert not failures, "Reward integrity tests failed."

print("All extended reward tests passed.")