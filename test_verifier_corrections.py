"""Regression checks for the two audited failure mechanisms."""
from verifier import verify_scientific, verify_numeric

cases = [
    ("141.8 degrees Fahrenheit", 141.8, "degF", 0.05, True),
    ("170.6 degrees Fahrenheit", 170.6, "degF", 0.05, True),
    ("255.2 degrees Fahrenheit", 255.2, "degF", 0.05, True),
    ("141.8 °F", 141.8, "degF", 0.05, True),
    ("0 degrees Celsius", 32, "degF", 0.05, True),
    ("141.8 degrees Celsius", 141.8, "degF", 0.05, False),
    ("140.8 degrees Fahrenheit", 141.8, "degF", 0.05, False),
    ("141.8 degrees Fahrenheit?", 141.8, "degF", 0.05, False),
    ("2.312 g", 2.3125, "g", 0.0005, True),
    ("2.313 g", 2.3125, "g", 0.0005, True),
    ("2.311 g", 2.3125, "g", 0.0005, False),
    ("2.314 g", 2.3125, "g", 0.0005, False),
    ("2.313 kg", 2.3125, "g", 0.0005, False),
    ("15 N?", 15, "N", 0.001, False),
]

if __name__ == "__main__":
    for answer, reference, unit, tolerance, expected in cases:
        result = verify_scientific(answer, reference, unit, tolerance)
        assert result == expected, (answer, result, expected)
    assert verify_numeric("2.312", 2.3125, 0.0005)
    assert verify_numeric("2.313", 2.3125, 0.0005)
    assert not verify_numeric("2.314", 2.3125, 0.0005)
    print(f"Correction regression tests passed: {len(cases) + 3}/{len(cases) + 3}")
