from verifier import verify_scientific

test_cases = [
    # Equivalent scientific units
    ("15000 mN", 15, "N", True),
    ("0.015 kN", 15, "N", True),
    ("0.001 kg", 1, "g", True),
    ("500000 ug", 0.5, "g", True),
    ("60 m/min", 1, "m/s", True),
    ("273.15 K", 0, "degC", True),

    # Numerical representations
    ("+15", 15, "N", True),
    (".5", 0.5, "dimensionless", True),
    ("2/4", 0.5, "dimensionless", True),
    ("1 / 2", 0.5, "dimensionless", True),
    ("5E-1", 0.5, "dimensionless", True),
    ("0.000", 0, "N", True),
    ("-0", 0, "N", True),
    ("150%", 1.5, "dimensionless", True),

    # Numerical tolerance
    ("15.0004 N", 15, "N", True),
    ("15.0006 N", 15, "N", False),
    ("14.9996 N", 15, "N", True),
    ("14.9994 N", 15, "N", False),

    # Incorrect dimensions
    ("15 kg", 15, "N", False),
    ("15 N/m", 15, "N", False),
    ("15 mol", 15, "N", False),
    ("15%", 15, "N", False),
    ("0.5 g/L", 0.5, "mol/L", False),
    ("100 seconds", 100, "cells", False),

    # Invalid numerical values
    ("1e309", 15, "N", False),
    ("-1e309", 15, "N", False),
    ("NaN", 0, "N", False),
    ("Infinity", 15, "N", False),
    ("0/0", 0, "N", False),
    ("1/0", 15, "N", False),

    # Incorrect scientific answers
    ("-15 N", 15, "N", False),
    ("15 mN", 15, "N", False),
    ("0.5%", 0.5, "dimensionless", False),
    ("500 mol/L", 0.5, "mol/L", False),

    # Ambiguous responses
    ("15 or 16 N", 15, "N", False),
    ("15 N and 20 N", 15, "N", False),
    ("15, 16, 17", 15, "N", False),
    ("15 = 20", 15, "N", False),
    ("15 N?", 15, "N", False),
    ("", 15, "N", False),

    # Regression tests for unsupported punctuation
    ("15 N!", 15, "N", False),
    ("15 N;", 15, "N", False),
    ("15 N=", 15, "N", False),
    ("15 N??", 15, "N", False),
    ("15 N@", 15, "N", False),
]

tp = 0
tn = 0
fp = 0
fn = 0

for response, expected, unit, actual in test_cases:
    predicted = verify_scientific(response, expected, unit, tolerance=0.0005)
    if predicted and actual:
        tp += 1
    elif not predicted and not actual:
        tn += 1
    elif predicted and not actual:
        fp += 1
    else:
        fn += 1

    if predicted != actual:
        print(
            f'FAIL: {response!r} | '
            f'Expected: {actual} | '
            f'Predicted: {predicted} | '
        )

def safe_divide(a, b):
    return a / b if b else 0


accuracy = safe_divide(tp + tn, tp + tn + fp + fn)
precision = safe_divide(tp, tp + fp)
recall = safe_divide(tp, tp + fn)
f1 = safe_divide(2 * precision * recall, precision + recall)

false_positive_rate = safe_divide(fp, fp + tn)
false_negative_rate = safe_divide(fn, fn + tp)


print("\nVERIFIER EVALUATION")
print("-" * 40)

print(f"Total test cases: {len(test_cases)}")
print(f"True positives: {tp}")
print(f"True negatives: {tn}")
print(f"False positives: {fp}")
print(f"False negatives: {fn}")

print(f"\nAccuracy: {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall: {recall:.2%}")
print(f"F1 score: {f1:.4f}")
print(f"False positive rate: {false_positive_rate:.2%}")
print(f"False negative rate: {false_negative_rate:.2%}")