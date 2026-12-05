from answer_extractor import extract_final_answer

test_cases = [
    ("FINAL_ANSWER: 15 N", "15 N"),

    (
        "F = 5 * 3\nFINAL_ANSWER: 15 N",
        "15 N"
    ),

    ("FINAL_ANSWER: 1/2", "1/2"),

    ("FINAL_ANSWER: 50%", "50%"),

    ("FINAL_ANSWER: 500 mmol/L", "500 mmol/L"),

    ("final_answer: 15 N", "15 N"),

    ("  FINAL_ANSWER: 15 N  ", "15 N"),

    # Multiple final answers
    (
        "FINAL_ANSWER: 15 N\nFINAL_ANSWER: 20 N",
        None
    ),

    # Missing answer marker
    ("The answer is 15 N", None),

    # Empty responses
    ("FINAL_ANSWER:", None),
    ("", None),

    # Additional content after final answer
    (
        "FINAL_ANSWER: 15 N\nActually, it might be 20 N.",
        None
    ),

    # Invalid input
    (None, None),

    # Reasoning content appearing in the final response
    (
        "Calculations...\n</think>\nFINAL_ANSWER: 4 N",
        "4 N"
    ),

    (
        "<think>Calculations...</think>\nFINAL_ANSWER: 4 N",
        "4 N"
    ),

    (
        "FINAL_ANSWER: 4 N\n</think>\nFINAL_ANSWER: 4 N",
        "4 N"
    ),

    # Only evaluate the declared answer after reasoning
    (
        "FINAL_ANSWER: 20 N\n</think>\nFINAL_ANSWER: 4 N",
        "4 N"
    ),

    # Reject multiple answers after the thinking section
    (
        "</think>\nFINAL_ANSWER: 4 N\nFINAL_ANSWER: 20 N",
        None
    ),

    # Reject malformed thinking boundaries
    (
        "<think>FINAL_ANSWER: 4 N",
        None
    ),

    (
        "</think></think>\nFINAL_ANSWER: 4 N",
        None
    ),

    (
        "FINAL_ANSWER: 4 N\n</think>",
        None
    ),
]

passed = 0

for response, expected in test_cases:

    result = extract_final_answer(response)

    if result == expected:
        passed += 1
        print(f"PASS: {response!r}")
    else:
        print(
            f"FAIL: {response!r} | "
            f"Expected: {expected!r} | "
            f"Received: {result!r}"
        )

print(f"\nTests passed: {passed}/{len(test_cases)}")

assert passed == len(test_cases)