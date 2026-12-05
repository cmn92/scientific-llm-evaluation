"""Analyze the frozen held-out benchmark without rescoring or regenerating responses."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path('results')
MODELS = {'gemma3:1b', 'deepseek/deepseek-v4.1-flash',
          'google/gemini-3.8-flash', 'anthropic/claude-opus-5.5'}


def load(path):
    return json.loads(path.read_text())


def grouped_accuracy(records, field):
    groups = defaultdict(list)
    for r in records:
        groups[r[field]].append(r['v3_correct'])
    return {key: {'correct': sum(vals), 'total': len(vals),
                  'accuracy': mean(vals)} for key, vals in sorted(groups.items())}


def finish_reason(r):
    return str((r.get('metadata') or {}).get('finish_reason') or 'unknown')


def main():
    dataset = load(Path('data/scientific_heldout.json'))
    refs = {p['id']: p for p in dataset}
    if len(dataset) != 100 or len(refs) != 100:
        raise ValueError('Expected 100 unique held-out questions')
    dev_rows = load(ROOT / 'analysis/model_summary_rescored.json')
    dev = {r['model']: r for r in dev_rows}
    if set(dev) != MODELS or any(r['runs'] != 3 or r['total_responses'] != 300 for r in dev_rows):
        raise ValueError('Expected complete rescored development summary')
    runs = {}
    for path in sorted((ROOT / 'heldout').glob('*_run_1.json')):
        rows = load(path)
        if len(rows) != len(refs) or {r['problem_id'] for r in rows} != set(refs):
            raise ValueError(f'Incomplete or mismatched dataset: {path}')
        model = rows[0]['model']
        if model in runs or model not in MODELS:
            raise ValueError(f'Duplicate or unexpected model: {model}')
        for r in rows:
            p = refs[r['problem_id']]
            if r['model'] != model or int(r['run_id']) != 1:
                raise ValueError(f'Mixed run in {path}')
            for rk, pk in [('question','question'), ('expected_answer','answer'),
                           ('expected_unit','unit'), ('tolerance','tolerance'),
                           ('category','category'), ('topic','topic'), ('difficulty','difficulty')]:
                if r[rk] != p[pk]:
                    raise ValueError(f'Reference mismatch: {r["problem_id"]} {rk}')
            for field in ['v1_correct','v2_correct','v3_correct','format_error']:
                if type(r[field]) is not bool:
                    raise ValueError(f'Non-boolean {field} in {path}')
            if r['format_error'] and r['v3_correct']:
                raise ValueError(f'Correct response has format error in {path}')
        runs[model] = rows
    if set(runs) != MODELS:
        raise ValueError(f'Missing models: {MODELS - set(runs)}')
    summary = []
    failures = []
    for model, rows in sorted(runs.items()):
        correct = sum(r['v3_correct'] for r in rows)
        format_errors = [r for r in rows if r['format_error']]
        n_valid = len(rows) - len(format_errors)
        cost_values = [(r.get('metadata') or {}).get('usage', {}).get('cost')
                       for r in rows]
        cost_values = [v for v in cost_values if isinstance(v,(int,float))]
        summary.append({
            'model': model, 'runs': 1, 'total_responses': len(rows),
            **{f'v{v}_accuracy': mean(r[f'v{v}_correct'] for r in rows) for v in (1,2,3)},
            'development_v3_accuracy': dev[model]['v3_accuracy'],
            'accuracy_change_pp': 100*(correct/len(rows)-dev[model]['v3_accuracy']),
            'format_error_count': len(format_errors),
            'format_error_rate': len(format_errors)/len(rows),
            'development_format_error_rate': dev[model]['format_error_rate'],
            'accuracy_among_format_compliant': correct/n_valid if n_valid else None,
            'format_error_finish_reasons': dict(Counter(finish_reason(r) for r in format_errors)),
            'all_finish_reasons': dict(Counter(finish_reason(r) for r in rows)),
            'mean_inference_time': mean(r['inference_time_seconds'] for r in rows),
            'recorded_api_cost': sum(cost_values) if cost_values else None,
            'responses_with_recorded_cost': len(cost_values),
            'category': grouped_accuracy(rows,'category'),
            'difficulty': grouped_accuracy(rows,'difficulty'),
            'topic': grouped_accuracy(rows,'topic'),
        })
        for r in rows:
            if not r['v3_correct']:
                failures.append({**r, 'diagnostic_finish_reason': finish_reason(r)})
    out = ROOT / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    (out/'heldout_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'heldout_failures.json').write_text(json.dumps(failures,indent=2)+'\n')
    print('HELD-OUT RESULTS (one run per model)')
    print(f'{"Model":<35} {"V3":>8} {"Change pp":>10} {"Format errors":>14}')
    for s in summary:
        print(f'{s["model"]:<35} {s["v3_accuracy"]:>8.2%} {s["accuracy_change_pp"]:>+10.2f} {s["format_error_count"]:>14}')
    gemma = next(s for s in summary if s['model']=='gemma3:1b')
    print('\nGEMMA FORMAT FAILURE DIAGNOSTICS')
    print('All finish reasons:', gemma['all_finish_reasons'])
    print('Format-error finish reasons:', gemma['format_error_finish_reasons'])
    for r in failures:
        if r['model']=='gemma3:1b' and r['format_error']:
            m = r.get('metadata') or {}
            print(r['problem_id'], 'finish:', finish_reason(r), 'tokens:', m.get('generated_tokens','unknown'))
    print('\nFormal held-out responses:', sum(s['total_responses'] for s in summary))
    print('Saved: results/analysis/heldout_summary.json')
    print('Saved: results/analysis/heldout_failures.json')

if __name__ == '__main__':
    main()
