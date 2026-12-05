from verifier import (
    verify_exact,
    verify_numeric,
    verify_scientific
)

test_cases = [
    # Numerical equivalence
    ("15", 15, "N", True),
    ("15.0", 15, "N", True),
    (" 15 ", 15, "N", True),
    ("0.5", 0.5, "dimensionless", True),
    ("1/2", 0.5, "dimensionless", True),
    ("50%", 0.5, "dimensionless", True),
    ("5e-1", 0.5, "dimensionless", True),

    # Scientific notation
    ("5 × 10⁻¹", 0.5, "dimensionless", True),
    ("2 x 10^3", 2000, "J", True),

    # Unit conversions
    ("15 N", 15, "N", True),
    ("500 mg", 0.5, "g", True),
    ("500 mmol/L", 0.5, "mol/L", True),
    ("1/2 mol/L", 0.5, "mol/L", True),
    ("1000 J", 1, "kJ", True),
    ("36 km/h", 10, "m/s", True),
    ("1 g/cm³", 1000, "kg/m^3", True),

    # Temperature conversions
    ("32 °F", 0, "degC", True),
    ("100 °C", 212, "degF", True),

    # Negative and zero values
    ("−5 m/s²", -5, "m/s^2", True),
    ("0 N", 0, "N", True),

    # Percentage answers
    ("50%", 50, "%", True),
    ("0.5 dimensionless", 50, "%", True),

    # Biological counts
    ("100 cells", 100, "cells", True),

    # Incorrect answers
    ("16", 15, "N", False),
    ("15 kg", 15, "N", False),
    ("0.05 mol/L", 0.5, "mol/L", False),
    ("500 g", 0.5, "g", False),
    ("50%", 50, "N", False),
    ("10 bananas", 10, "N", False),

    # Malformed or adversarial answers
    ("NaN", 15, "N", False),
    ("inf", 15, "N", False),
    ("1/0", 15, "N", False),
    ("", 15, "N", False),
    ("15 or 20", 15, "N", False),
    ("The answer might be 15", 15, "N", False)
]


passed = 0

for response, expected, unit, correct in test_cases:

    result = verify_scientific(
        response,
        expected,
        unit,
        tolerance=0.0005
    )

    success = result == correct

    if success:
        passed += 1

    status = "PASS" if success else "FAIL"

    print(
        f"{status} | "
        f"Response: {response!r} | "
        f"Expected: {correct} | "
        f"Verifier: {result}"
    )


print("-" * 60)
print(f"Tests passed: {passed}/{len(test_cases)}")
print(f"Test accuracy: {passed / len(test_cases):.2%}")

assert passed == len(test_cases), "Some verifier tests failed"