"""Scientific answer verification, revision 3.1 (unit aliases and decimal boundaries)."""
import math
import re
from decimal import Decimal
from fractions import Fraction
import pint

ureg = pint.UnitRegistry()


def verify_exact(model_answer, expected_answer):
    return str(model_answer).strip() == str(expected_answer).strip()


def parse_number(answer):
    answer = str(answer).strip()
    try:
        value = float(answer)
    except ValueError:
        try:
            value = float(Fraction(answer))
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
    if not math.isfinite(value):
        return None
    return value


def within_tolerance(predicted, expected, tolerance):
    """Compare decimal representations of finite numbers at an inclusive boundary."""
    if not all(math.isfinite(v) for v in (predicted, expected, tolerance)):
        return False
    if tolerance < 0:
        return False
    return abs(Decimal(str(predicted)) - Decimal(str(expected))) <= Decimal(str(tolerance))


def verify_numeric(model_answer, expected_answer, tolerance=0.001):
    predicted = parse_number(model_answer)
    expected = parse_number(expected_answer)
    if predicted is None or expected is None:
        return False
    return within_tolerance(predicted, expected, tolerance)


def normalize_answer(answer):
    answer = str(answer).strip()
    superscripts = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
    answer = re.sub(
        r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+",
        lambda match: "^" + match.group().translate(superscripts),
        answer
    )
    answer = answer.replace("−", "-")
    answer = answer.replace("·", "*")
    answer = answer.replace("°C", "degC")
    answer = answer.replace("°F", "degF")

    # Recognize written-out absolute temperature units, not arbitrary prose.
    answer = re.sub(r"\bdegrees?\s+fahrenheit\b", "degF", answer, flags=re.IGNORECASE)
    answer = re.sub(r"\bdegrees?\s+celsius\b", "degC", answer, flags=re.IGNORECASE)

    answer = re.sub(
        r"\s*[×x*]\s*10\s*\^\s*([+-]?\d+)",
        r"e\1", answer
    )
    return answer


def parse_quantity(answer):
    answer = normalize_answer(answer)
    number_pattern = (
        r"[+-]?\d+\s*/\s*[+-]?\d+"
        r"|"
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][+-]?\d+)?"
    )
    pattern = rf"^({number_pattern})\s*(.*?)$"
    match = re.fullmatch(pattern, answer)
    if match is None:
        return None, None
    number_text = match.group(1)
    unit_text = match.group(2).strip()
    # Retain the adversarial-test guard against unsupported unit characters.
    if not re.fullmatch(r"[A-Za-zµμ%0-9*/^+\-\s]*", unit_text):
        return None, None
    number_text = re.sub(r"\s+", "", number_text)
    return parse_number(number_text), unit_text


def verify_scientific(model_answer, expected_answer,
                      expected_unit="dimensionless", tolerance=0.001):
    predicted, predicted_unit = parse_quantity(model_answer)
    expected = parse_number(expected_answer)
    if predicted is None or expected is None:
        return False
    # Preserve the existing policy: absent units imply the requested unit.
    if not predicted_unit:
        predicted_unit = expected_unit
    if expected_unit == "cells":
        if predicted_unit not in ["cell", "cells"]:
            return False
        converted = predicted
    else:
        try:
            quantity = ureg.Quantity(predicted, predicted_unit)
            converted = quantity.to(expected_unit).magnitude
        except (pint.errors.PintError, ValueError, TypeError, OverflowError):
            return False
    return within_tolerance(converted, expected, tolerance)
