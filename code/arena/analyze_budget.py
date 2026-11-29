"""Deterministic offline analysis of the matched VLM inference-budget study.

Usage: python arena/analyze_budget.py STUDY_DIRECTORY [--output DIRECTORY]

The study directory contains plan.json and games/*/{manifest,summary}.json.
Only plan.evaluation.contexts enter comparisons; pilot episodes are inventoried
separately. Missing, duplicate and invalid runs are retained in the exports.
Paired differences are descriptive results on the planned grid, not evidence
of equivalence or population noninferiority. No simulation or model is called.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


QUESTION = 'How much VLM inference can we remove before friendly losses or mission failures increase?'
OUTCOMES = {'victory', 'defeat', 'draw', 'time_limit'}
COST_FIELDS = ('ticks', 'active_controller_ticks', 'calls', 'prompt_tokens',
               'completion_tokens', 'inference_seconds')
PAIR_METRICS = ('casualties', 'mission_failure', 'calls', 'total_tokens',
                'inference_seconds', 'calls_per_active_tick', 'tokens_per_active_tick')


def _read(path):
    return json.loads(path.read_text())


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return value


def _error_count(value, name):
    return len(value) if isinstance(value, list) else _count(value, name)


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')
    return value


def _ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def _savings(value, reference):
    return 1 - value / reference if value is not None and reference else None


def _pair_counts(values):
    return {'improved': sum(v < 0 for v in values), 'unchanged': sum(v == 0 for v in values),
            'worsened': sum(v > 0 for v in values)}


def _plan_inventory(plan):
    arms = [a['id'] if isinstance(a, dict) else a for a in plan['arms']]
    if not arms or len(set(arms)) != len(arms) or 'dense' not in arms:
        raise ValueError('plan arms must be unique and include dense')
    inventories = {}
    for phase in ('evaluation', 'pilot'):
        contexts = plan.get(phase, {}).get('contexts', [])
        inventory = {}
        for context in contexts:
            key = str(context['context_id'])
            if key in inventory:
                raise ValueError(f'Duplicate {phase} context: {key}')
            inventory[key] = context
        inventories[phase] = inventory
    if not inventories['evaluation']:
        raise ValueError('plan must declare evaluation.contexts, including entirely missing contexts')
    return arms, inventories


def _load_run(directory, study, arms, inventories):
    row = {'run': str(directory.relative_to(study)), 'phase': None, 'block': None,
           'arm': None, 'classification': 'invalid', 'issues': [], 'cost_issues': [], 'eligible': False,
           'zero_model_error': False, 'context': None, 'initial_fingerprint': None}
    hashes = {}
    for name in ('manifest.json', 'summary.json', 'ticks.jsonl', 'environment.jsonl'):
        path = directory / name
        if path.is_file():
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    row['artifact_sha256'] = hashes
    try:
        manifest = _read(directory / 'manifest.json')
        config = manifest['config']
        row.update(phase=config['phase'], block=str(config['block']), arm=config['arm'],
                   context=config['context'])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        row['issues'].append(f'invalid_manifest: {type(exc).__name__}')
        return row
    if row['phase'] not in inventories:
        row['issues'].append('unplanned_phase')
    elif row['block'] not in inventories[row['phase']]:
        row['issues'].append('unplanned_block')
    if row['arm'] not in arms:
        row['issues'].append('unplanned_arm')
    try:
        summary = _read(directory / 'summary.json')
    except (OSError, ValueError, TypeError) as exc:
        row['issues'].append(f'invalid_summary: {type(exc).__name__}')
        return row
    if not isinstance(summary, dict):
        row['issues'].append('invalid_summary: expected_object')
        return row
    row.update(status=summary.get('status'), outcome=summary.get('outcome'),
               truncated=summary.get('truncated'), initial_fingerprint=summary.get('initial_fingerprint'))
    # Keep available costs from failed attempts; never replace missing telemetry
    # with zero and never use their outcomes in performance comparisons.
    for key in COST_FIELDS:
        value = summary.get(key)
        try:
            row[key] = _number(value, key) if key == 'inference_seconds' else _count(value, key)
        except ValueError:
            row[key] = None
            issue_list = row['cost_issues'] if key in ('prompt_tokens', 'completion_tokens') else row['issues']
            issue_list.append(f'invalid_metric:{key}')
    for key in ('prompt_tokens', 'completion_tokens'):
        row[f'{key}_known'] = row[key]
    known_token_parts = [row[f'{k}_known'] for k in ('prompt_tokens', 'completion_tokens')
                         if row[f'{k}_known'] is not None]
    row['total_tokens_known'] = sum(known_token_parts) if known_token_parts else None
    try:
        row['token_telemetry_missing_calls'] = _count(summary.get('token_telemetry_missing_calls', 0),
                                                     'token_telemetry_missing_calls')
    except ValueError:
        row['token_telemetry_missing_calls'] = None
        row['cost_issues'].append('invalid_token_telemetry_missing_calls')
    row['token_telemetry_complete'] = (row['token_telemetry_missing_calls'] == 0
                                      and all(row[f'{k}_known'] is not None for k in ('prompt_tokens', 'completion_tokens')))
    if not row['token_telemetry_complete']:
        row['prompt_tokens'] = row['completion_tokens'] = None
    try:
        row['errors'] = _error_count(summary.get('errors', 0), 'errors')
        row['model_errors'] = _error_count(summary.get('model_errors', 0), 'model_errors')
        # Undifferentiated errors conservatively invalidate performance. An
        # explicit execution_errors field lets valid fallback games remain in
        # operational outcomes while a clean-model sensitivity stays separate.
        row['execution_errors'] = _error_count(
            summary.get('execution_errors', row['errors']), 'execution_errors')
        if row['errors'] < max(row['model_errors'], row['execution_errors']):
            row['issues'].append('inconsistent_error_counts')
    except ValueError:
        row['issues'].append('invalid_error_counts')
    if row['status'] != 'completed':
        row['issues'].append('execution_not_completed')
    if row.get('execution_errors', 1):
        row['issues'].append('execution_errors')
    if row['outcome'] not in OUTCOMES:
        row['issues'].append('invalid_outcome')
    if type(row['truncated']) is not bool:
        row['issues'].append('invalid_truncation_flag')
    elif row['truncated'] != (row['outcome'] == 'time_limit'):
        row['issues'].append('inconsistent_truncation')
    if row['initial_fingerprint'] in (None, '', {}):
        row['issues'].append('missing_initial_fingerprint')
    try:
        survivors, deaths = summary['friendly_survivors'], summary['friendly_deaths']
        if not isinstance(survivors, list) or not isinstance(deaths, list) or len(survivors) != 2 or len(deaths) != 2:
            raise ValueError('Expected two squad counts')
        survivors = [_count(v, 'friendly_survivors') for v in survivors]
        deaths = [_count(v, 'friendly_deaths') for v in deaths]
        row.update(friendly_survivors=survivors, friendly_deaths=deaths,
                   initial_friendly=[a + b for a, b in zip(survivors, deaths)],
                   casualties=sum(deaths), mission_failure=int(row['outcome'] != 'victory'),
                   enemy_confirmed_deaths=_count(summary['enemy_confirmed_deaths'], 'enemy_confirmed_deaths'),
                   game_loops=_count(summary['game_loops'], 'game_loops'))
    except (ValueError, TypeError, KeyError):
        row['issues'].append('invalid_native_endpoint')
    if all(row.get(k) is not None for k in ('prompt_tokens', 'completion_tokens')):
        row['total_tokens'] = row['prompt_tokens'] + row['completion_tokens']
    else:
        row['total_tokens'] = None
    row['calls_per_active_tick'] = (_ratio(row['calls'], row['active_controller_ticks'])
                                    if row['calls'] is not None and row['active_controller_ticks'] is not None else None)
    row['tokens_per_active_tick'] = (_ratio(row['total_tokens'], row['active_controller_ticks'])
                                     if row['total_tokens'] is not None and row['active_controller_ticks'] is not None else None)
    row['inference_seconds_per_active_tick'] = (_ratio(row['inference_seconds'], row['active_controller_ticks'])
                                               if row['inference_seconds'] is not None and row['active_controller_ticks'] is not None else None)
    if row.get('active_controller_ticks') == 0:
        row['issues'].append('zero_active_controller_ticks')
    if not row['issues']:
        row['eligible'] = True
        row['zero_model_error'] = row.get('model_errors') == 0
        row['classification'] = 'pilot' if row['phase'] == 'pilot' else 'evaluation'
    return row


def _paired_row(block, arm, entries):
    row = {'block': block, 'arm': arm, 'status': 'excluded', 'issues': [],
           'dense_run': None, 'arm_run': None, 'zero_model_error_pair': False}
    chosen = {}
    for name, label in (('dense', 'dense'), (arm, 'arm')):
        candidates = entries.get(name, [])
        if len(candidates) != 1:
            row['issues'].append(f'{label}_missing' if not candidates else f'{label}_duplicate')
        else:
            chosen[label] = candidates[0]
            row[f'{label}_run'] = candidates[0]['run']
            if not candidates[0]['eligible']:
                row['issues'].append(f'{label}_invalid')
    if row['issues']:
        return row
    dense, other = chosen['dense'], chosen['arm']
    for key in ('context', 'initial_fingerprint', 'initial_friendly'):
        if _canonical(dense[key]) != _canonical(other[key]):
            row['issues'].append(f'{key}_mismatch')
    if row['issues']:
        return row
    row['status'] = 'paired'
    row['zero_model_error_pair'] = dense['zero_model_error'] and other['zero_model_error']
    row['token_comparison_complete'] = dense['token_telemetry_complete'] and other['token_telemetry_complete']
    for key in (*PAIR_METRICS, 'active_controller_ticks', 'prompt_tokens', 'completion_tokens',
                'inference_seconds_per_active_tick', 'model_errors'):
        row[f'dense_{key}'], row[f'arm_{key}'] = dense[key], other[key]
        row[f'delta_{key}'] = other[key] - dense[key] if other[key] is not None and dense[key] is not None else None
    for key in ('prompt_tokens_known', 'completion_tokens_known', 'total_tokens_known', 'token_telemetry_missing_calls'):
        row[f'dense_{key}'], row[f'arm_{key}'] = dense[key], other[key]
    for key in ('calls', 'total_tokens', 'inference_seconds', 'calls_per_active_tick', 'tokens_per_active_tick'):
        row[f'{key}_saved_fraction'] = _savings(other[key], dense[key])
    row['any_endpoint_worsened'] = row['delta_casualties'] > 0 or row['delta_mission_failure'] > 0
    return row


def _aggregate_pairs(rows, planned):
    rows = [r for r in rows if r['status'] == 'paired']
    result = {'planned_pairs': planned, 'valid_pairs': len(rows), 'unavailable_pairs': planned - len(rows),
              'interpretation': 'Descriptive paired differences on the fixed planned contexts; no equivalence claim.'}
    if not rows:
        result.update(mean_delta_casualties=None, mean_delta_mission_failure=None,
                      observed_mean_constraints_satisfied=None, any_endpoint_worsened=None)
        return result
    result['metric_pair_counts'] = {}
    for key in PAIR_METRICS:
        available = [r for r in rows if r[f'delta_{key}'] is not None]
        result['metric_pair_counts'][key] = len(available)
        for side in ('dense', 'arm', 'delta'):
            result[f'mean_{side}_{key}'] = mean(r[f'{side}_{key}'] for r in available) if available else None
    for key in ('casualties', 'mission_failure'):
        result[f'{key}_pairs'] = _pair_counts([r[f'delta_{key}'] for r in rows])
    result['any_endpoint_worsened'] = sum(r['any_endpoint_worsened'] for r in rows)
    result['no_observed_pair_harm'] = result['any_endpoint_worsened'] == 0
    result['observed_mean_constraints_satisfied'] = (
        result['mean_delta_casualties'] <= 0 and result['mean_delta_mission_failure'] <= 0)
    result['zero_model_error_pairs'] = sum(r['zero_model_error_pair'] for r in rows)
    token_rows = [r for r in rows if r['token_comparison_complete']]
    result['token_comparison_pairs'] = len(token_rows)
    result['token_unavailable_pairs'] = len(rows) - len(token_rows)
    for side in ('dense', 'arm'):
        totals = {key: sum(r[f'{side}_{key}'] for r in rows)
                  for key in ('calls', 'inference_seconds', 'active_controller_ticks', 'model_errors')}
        totals['token_comparison_pairs'] = len(token_rows)
        totals['token_comparison_active_controller_ticks'] = sum(r[f'{side}_active_controller_ticks'] for r in token_rows)
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            totals[key] = sum(r[f'{side}_{key}'] for r in token_rows) if token_rows else None
            known = [r[f'{side}_{key}_known'] for r in rows if r[f'{side}_{key}_known'] is not None]
            totals[f'{key}_known'] = sum(known) if known else None
            totals[f'{key}_known_runs'] = len(known)
        totals['calls_per_active_tick'] = _ratio(totals['calls'], totals['active_controller_ticks'])
        totals['tokens_per_active_tick'] = _ratio(totals['total_tokens'], totals['token_comparison_active_controller_ticks'])
        totals['inference_seconds_per_active_tick'] = _ratio(totals['inference_seconds'], totals['active_controller_ticks'])
        result[f'{side}_costs'] = totals
    result['saved_fractions'] = {
        key: _savings(result['arm_costs'][key], result['dense_costs'][key])
        for key in ('calls', 'total_tokens', 'inference_seconds', 'calls_per_active_tick', 'tokens_per_active_tick')}
    return result


def analyze(study_directory):
    """Read a study and return JSON-compatible summary plus CSV row collections."""
    study = Path(study_directory)
    plan = _read(study / 'plan.json')
    arms, inventories = _plan_inventory(plan)
    games = study / 'games'
    directories = sorted(p for p in games.iterdir() if p.is_dir()) if games.exists() else []
    runs = [_load_run(p, study, arms, inventories) for p in directories]
    indexed = defaultdict(lambda: defaultdict(list))
    for row in runs:
        if row['phase'] == 'evaluation' and row['block'] in inventories['evaluation'] and row['arm'] in arms:
            indexed[row['block']][row['arm']].append(row)
    pairs, blocks = [], []
    for block in sorted(inventories['evaluation']):
        entries = indexed[block]
        block_pairs = [_paired_row(block, arm, entries) for arm in arms if arm != 'dense']
        pairs.extend(block_pairs)
        missing = [arm for arm in arms if not entries.get(arm)]
        duplicates = [arm for arm in arms if len(entries.get(arm, [])) > 1]
        invalid = [arm for arm in arms if len(entries.get(arm, [])) == 1 and not entries[arm][0]['eligible']]
        pair_issues = sorted({issue for row in block_pairs for issue in row['issues']})
        complete = not missing and not duplicates and not invalid and all(r['status'] == 'paired' for r in block_pairs)
        blocks.append({'block': block, 'complete': complete, 'missing_arms': missing,
                       'duplicate_arms': duplicates, 'invalid_arms': invalid, 'pair_issues': pair_issues,
                       'runs_found': sum(len(v) for v in entries.values())})
        for row in block_pairs:
            row['complete_block'] = complete
    comparisons = {}
    for arm in arms:
        if arm == 'dense':
            continue
        selected = [r for r in pairs if r['arm'] == arm]
        comparisons[arm] = {
            'operational': _aggregate_pairs(selected, len(inventories['evaluation'])),
            'zero_model_error_sensitivity': _aggregate_pairs(
                [r for r in selected if r['zero_model_error_pair']], len(inventories['evaluation'])),
            'complete_block_sensitivity': _aggregate_pairs(
                [r for r in selected if r['complete_block']], len(inventories['evaluation'])),
            'exclusion_counts': dict(sorted(Counter(issue for r in selected for issue in r['issues']).items())),
        }
    attempted_costs = {}
    for arm in arms:
        selected = [r for r in runs if r['phase'] == 'evaluation' and r['block'] in inventories['evaluation'] and r['arm'] == arm]
        attempted_costs[arm] = {'attempts': len(selected), 'eligible_attempts': sum(r['eligible'] for r in selected)}
        for key in (*COST_FIELDS, 'total_tokens', 'prompt_tokens_known', 'completion_tokens_known',
                    'total_tokens_known', 'token_telemetry_missing_calls'):
            observed = [r[key] for r in selected if r.get(key) is not None]
            attempted_costs[arm][key] = {'known_total': sum(observed) if observed or not selected else None,
                                       'attempts_with_metric': len(observed),
                                       'attempts_missing_metric': len(selected) - len(observed)}
    summary = {
        'schema_version': 1, 'question': QUESTION,
        'plan_sha256': hashlib.sha256((study / 'plan.json').read_bytes()).hexdigest(),
        'planned_evaluation_blocks': len(inventories['evaluation']),
        'planned_evaluation_runs': len(inventories['evaluation']) * len(arms),
        'planned_pilot_blocks': len(inventories['pilot']),
        'pilot_runs_found': sum(r['phase'] == 'pilot' for r in runs),
        'pilot_runs_in_comparisons': 0, 'runs_found': len(runs),
        'complete_evaluation_blocks': sum(b['complete'] for b in blocks),
        'incomplete_evaluation_blocks': [b['block'] for b in blocks if not b['complete']],
        'run_classifications': dict(sorted(Counter(r['classification'] for r in runs).items())),
        'comparisons': comparisons, 'attempted_costs': attempted_costs,
        'analysis_rules': [
            'Pairs are matched by planned evaluation context_id and must share context, initial fingerprint and starting squad counts.',
            'Duplicate attempts are not selected automatically; their pair is excluded.',
            'Execution-invalid and incomplete attempts are inventoried, with known costs, outside performance comparisons.',
            'Completed time-limit games count as mission failures. Every nonvictory is a mission failure.',
            'Native-valid games with model errors remain in operational outcomes when execution_errors is explicitly zero.',
            'Zero-model-error sensitivity requires model_errors == 0; nonfatal operational dispatch errors remain included.',
            'Casualty and mission-failure differences are separate joint constraints; savings cannot compensate for either.',
            'Zero observed harm on this fixed grid does not establish equivalence, noninferiority or a population error bound.',
            'Cost rates divide actual calls or tokens by active-controller ticks; totals and paired outcomes are also reported.',
            'Incomplete token telemetry leaves outcomes and calls eligible, but exact token metrics are null. Known token subtotals are separate.',
            'Token comparisons use only pairs with complete telemetry on both sides, with explicit pair and active-tick denominators.',
            'No bootstrap, confidence interval, training-seed generalization or automatic preferred-arm selection is performed.',
        ],
    }
    return {'summary': summary, 'runs': runs, 'pairs': pairs, 'blocks': blocks}


def _write_csv(path, rows):
    columns = sorted({key for row in rows for key in row})
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _canonical(value) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def write_analysis(study_directory, output_directory=None):
    study = Path(study_directory)
    output = Path(output_directory) if output_directory else study / 'analysis'
    if output.resolve() == study.resolve() or output.resolve() == (study / 'games').resolve():
        raise ValueError('Analysis output must be separate from the input study and games directories')
    result = analyze(study)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(result['summary'], indent=2, sort_keys=True, allow_nan=False) + '\n')
    for name in ('runs', 'pairs', 'blocks'):
        _write_csv(output / f'{name}.csv', result[name])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study_directory', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = write_analysis(args.study_directory, args.output)
    print(json.dumps({'planned_evaluation_blocks': result['summary']['planned_evaluation_blocks'],
                      'complete_evaluation_blocks': result['summary']['complete_evaluation_blocks'],
                      'pilot_runs_in_comparisons': 0}, sort_keys=True))


if __name__ == '__main__':
    main()
