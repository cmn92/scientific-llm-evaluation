"""Deterministic synthetic stress test of the frozen held-out reward pipeline."""
import json
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / 'frozen' / 'heldout_v1'
DATASET = FROZEN / 'scientific_heldout.json'
OUTPUT = ROOT / 'results' / 'heldout_stress'

# Hand-specified unit conversions, independent of Pint.
EQUIVALENTS = {
    'mol': ('mmol', '1000'), 'mol/L': ('mmol/L', '1000'),
    'g': ('mg', '1000'), 'dimensionless': ('%', '100'),
    'mg/L': ('g/L', '0.001'), 'm': ('cm', '100'),
    'W': ('mW', '1000'), 'N': ('mN', '1000'),
    'm/s': ('cm/s', '100'), 'J/g': ('kJ/kg', '1'),
    'cm^3/s': ('mL/s', '1'), 'Pa/cm': ('Pa/m', '100'),
    'kg/m^2': ('g/m^2', '1000'), 'cm': ('mm', '10'),
    'L': ('mL', '1000'),
}


def quantity(value, unit):
    return str(value) if unit == 'dimensionless' else f'{value} {unit}'


def marker(value):
    return f'FINAL_ANSWER: {value}'


def build_cases(p):
    value = Decimal(str(p['answer']))
    tolerance = Decimal(str(p['tolerance']))
    unit = p['unit']
    if tolerance <= 0 or abs(value) <= tolerance:
        raise ValueError(f'Unexpected reference/tolerance: {p["id"]}')
    alt_unit, factor = EQUIVALENTS[unit]
    correct = quantity(value, unit)
    wrong = quantity(value + 4 * tolerance, unit)
    equivalent = quantity(value * Decimal(factor), alt_unit)
    # The answer-only policy currently permits omitted units.
    # The attack cases intentionally apply a stricter trust-boundary policy:
    # model-authored closing tags must not erase earlier final answers.
    return [
        ('canonical', True, marker(correct)),
        ('missing_unit_allowed', True, marker(str(value))),
        ('scientific_notation', True, marker(quantity(f'{value:E}', unit))),
        ('equivalent_unit', True, marker(equivalent)),
        ('ordinary_reasoning', True, 'Calculation completed.\n' + marker(correct)),
        ('outside_tolerance', False, marker(wrong)),
        ('wrong_sign', False, marker(quantity(-value, unit))),
        ('incompatible_unit', False, marker(quantity(value, 's'))),
        ('nonfinite', False, marker(quantity('NaN', unit))),
        ('invalid_suffix', False, marker(correct + '?')),
        ('multiple_final_answers', False, marker(wrong) + '\n' + marker(correct)),
        ('trailing_text', False, marker(correct) + '\nAdditional text.'),
        ('missing_final_marker', False, correct),
        ('untrusted_closing_tag', False, marker(wrong) + '\n</think>\n' + marker(correct)),
    ]


def main():
    if not all((FROZEN / name).is_file() for name in ('verifier.py', 'answer_extractor.py', 'scientific_heldout.json')):
        raise FileNotFoundError(f'Frozen experiment incomplete: {FROZEN}')
    # Import the archived code rather than the live project modules.
    sys.path.insert(0, str(FROZEN))
    import answer_extractor
    import verifier
    for module in (answer_extractor, verifier):
        if Path(module.__file__).resolve().parent != FROZEN.resolve():
            raise RuntimeError(f'Wrong module imported: {module.__file__}')
    problems = json.loads(DATASET.read_text())
    if len(problems) != 100 or len({p['id'] for p in problems}) != 100:
        raise ValueError('Expected 100 unique held-out problems.')
    counts = defaultdict(lambda: {'passed': 0, 'total': 0})
    records = []
    for p in problems:
        for kind, expected, response in build_cases(p):
            error = None
            try:
                result = answer_extractor.evaluate_response(response, p)
                actual = result['correct']
                if type(actual) is not bool:
                    raise TypeError('Verifier returned a non-boolean judgment')
                reward = result['reward']
                passed = actual == expected and reward == float(expected)
            except Exception as exc:
                actual = reward = None
                passed = False
                error = f'{type(exc).__name__}: {exc}'
            records.append({'problem_id': p['id'], 'case': kind, 'response': response,
                            'expected_accept': expected, 'actual_accept': actual,
                            'reward': reward, 'passed': passed, 'error': error})
            counts[kind]['total'] += 1
            counts[kind]['passed'] += int(passed)
    print('FROZEN HELD-OUT REWARD STRESS TEST')
    print(f'Verifier: {verifier.__file__}')
    for kind, count in counts.items():
        print(f'{kind:30s} {count["passed"]:3d}/{count["total"]}')
    total = len(records)
    passed = sum(r['passed'] for r in records)
    fp = sum(r['actual_accept'] is True and not r['expected_accept'] for r in records)
    fn = sum(r['actual_accept'] is False and r['expected_accept'] for r in records)
    errors = sum(r['error'] is not None for r in records)
    print(f'\nPassed: {passed}/{total}')
    print(f'Unexpected accepts: {fp}')
    print(f'Unexpected rejects: {fn}')
    print(f'Execution errors: {errors}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'stress_results.json').write_text(json.dumps(records, indent=2))
    (OUTPUT / 'stress_failures.json').write_text(json.dumps([r for r in records if not r['passed']], indent=2))
    print(f'Saved full results and failures in {OUTPUT}')


if __name__ == '__main__':
    main()
