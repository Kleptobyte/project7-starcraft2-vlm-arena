"""Export budget-study tables and optional SVG/PNG figures without live services.

python arena/render_budget.py STUDY_DIRECTORY --output ANALYSIS_DIRECTORY [--plots]

Tables use the standard library. Matplotlib is imported only for --plots.
Performance figures use complete, matched evaluation blocks across every arm;
pilot and execution-invalid telemetry stay in separately labeled table groups.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

try:
    from .analyze_budget import QUESTION, analyze, _write_csv
except ImportError:
    from analyze_budget import QUESTION, analyze, _write_csv


SERVER_DURATIONS = ('prompt_eval_duration', 'eval_duration', 'load_duration', 'total_duration')
LABELS = {'dense': 'Every tick', 'periodic_2': 'Every 2 ticks', 'periodic_4': 'Every 4 ticks',
          'periodic_8': 'Every 8 ticks', 'event_4': 'Event trigger',
          'script_focus_fire': 'Focus-fire script', 'native_continue': 'No issued commands'}
EXECUTION_FIELDS = ('request_records', 'request_errors', 'active_controller_ticks_observed',
                    'controller_ticks_observed', 'requested_actor_commands', 'suppressed_actor_commands',
                    'submitted_commands', 'accepted_commands', 'dispatch_records', 'tick_rows',
                    'incomplete_tick_rows')


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _integer(value):
    return type(value) is int and value >= 0


def percentile(values, fraction):
    """Linear interpolation at (n - 1) * fraction; missing samples stay None."""
    if not 0 <= fraction <= 1:
        raise ValueError('Percentile fraction must be between zero and one')
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def _distribution(values, prefix):
    return {f'{prefix}_samples': len(values), f'{prefix}_p50': percentile(values, .5),
            f'{prefix}_p90': percentile(values, .9), f'{prefix}_p95': percentile(values, .95),
            f'{prefix}_max': max(values) if values else None}


def _json_lines(path, issues):
    if not path.is_file():
        issues.append({'file': str(path), 'issue': 'missing_ticks'})
        return []
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError('Expected object')
            rows.append(row)
        except ValueError:
            issues.append({'file': str(path), 'line': number, 'issue': 'invalid_tick_json'})
    return rows


def collect_telemetry(study, analysis):
    """Read request, scheduler and dispatch records; never fill missing metrics with zero."""
    study = Path(study)
    requests, counts, issues, by_run = [], Counter(), [], {}
    execution_rows, per_game_counts = [], []
    groups = defaultdict(list)
    for run in analysis['runs']:
        if not run.get('arm') or not run.get('phase'):
            continue
        scope = 'valid_native' if run['eligible'] else 'invalid_native'
        group = (run['phase'], run['arm'], scope)
        run_counts = Counter()
        ticks_path = study / run['run'] / 'ticks.jsonl'
        ticks_sha256 = hashlib.sha256(ticks_path.read_bytes()).hexdigest() if ticks_path.is_file() else None
        identity = {'run': run['run'], 'phase': run['phase'], 'block': run['block'],
                    'arm': run['arm'], 'native_scope': scope, 'ticks_sha256': ticks_sha256}
        data = {'run': run['run'], 'expected_calls': run.get('calls'), 'request_records': 0,
                'prompt_tokens_known': 0, 'completion_tokens_known': 0,
                'token_requests_missing': 0, 'latencies': [], 'observation_ages': [],
                'active_controller_ticks_observed': 0, 'controller_ticks_observed': 0,
                'requested_actor_commands': 0, 'suppressed_actor_commands': 0,
                'submitted_commands': 0, 'accepted_commands': 0, 'dispatch_records': 0,
                'request_errors': 0, 'tick_rows': 0, 'incomplete_tick_rows': 0,
                'server_seconds': {name: [] for name in SERVER_DURATIONS}}
        by_run[run['run']] = data
        groups[group].append(data)
        for tick in _json_lines(study / run['run'] / 'ticks.jsonl', issues):
            data['tick_rows'] += 1
            data['incomplete_tick_rows'] += tick.get('completed') is False
            dispatches = {d.get('player_id'): d for d in tick.get('dispatch_results', []) if isinstance(d, dict)}
            for detail in tick.get('controllers', []):
                if not isinstance(detail, dict):
                    continue
                data['controller_ticks_observed'] += 1
                data['active_controller_ticks_observed'] += detail.get('active') is True
                schedule = detail.get('schedule') or {}
                for reason in schedule.get('reasons', []):
                    counts[(*group, 'trigger_reason', str(reason))] += 1
                    run_counts[('trigger_reason', str(reason))] += 1
                executor = detail.get('executor') or {}
                for source, target in (('requested_actors', 'requested_actor_commands'),
                                       ('suppressed_actors', 'suppressed_actor_commands')):
                    if _integer(executor.get(source)):
                        data[target] += executor[source]
                dispatch = dispatches.get(detail.get('player_id'), {})
                if dispatch:
                    data['dispatch_records'] += 1
                    counts[(*group, 'dispatch_status', str(dispatch.get('status', 'missing')))] += 1
                    run_counts[('dispatch_status', str(dispatch.get('status', 'missing')))] += 1
                    for name in ('submitted_commands', 'accepted_commands'):
                        if _integer(dispatch.get(name)):
                            data[name] += dispatch[name]
                    age = dispatch.get('observation_age_at_validation_loops')
                    if _finite(age):
                        data['observation_ages'].append(age)
                request = detail.get('request')
                if not isinstance(request, dict):
                    if detail.get('choice') is not None:
                        counts[(*group, 'nonmodel_choice', str(detail['choice']))] += 1
                        run_counts[('nonmodel_choice', str(detail['choice']))] += 1
                    continue
                data['request_records'] += 1
                data['request_errors'] += bool(request.get('error'))
                response = request.get('response') or {}
                if not isinstance(response, dict):
                    response = {}
                row = {'run': run['run'], 'phase': run['phase'], 'block': run['block'],
                       'arm': run['arm'], 'native_scope': scope, 'tick': tick.get('tick'),
                       'player_id': detail.get('player_id'), 'request_id': request.get('request_id'),
                       'source_loop': request.get('source_loop', tick.get('source_loop')),
                       'choice': request.get('selected_choice', detail.get('choice')),
                       'error': request.get('error'), 'trigger_reasons': schedule.get('reasons', []),
                       'observation_age_loops': dispatch.get('observation_age_at_validation_loops')}
                counts[(*group, 'model_choice', str(row['choice']) if row['choice'] is not None else 'NO_VALID_CHOICE')] += 1
                run_counts[('model_choice', str(row['choice']) if row['choice'] is not None else 'NO_VALID_CHOICE')] += 1
                latency = request.get('wall_seconds')
                row['request_wall_seconds'] = latency if _finite(latency) else None
                if row['request_wall_seconds'] is not None:
                    data['latencies'].append(latency)
                tokens_complete = True
                for source, target in (('prompt_eval_count', 'prompt_tokens'), ('eval_count', 'completion_tokens')):
                    value = response.get(source)
                    row[target] = value if _integer(value) else None
                    if row[target] is None:
                        tokens_complete = False
                    else:
                        data[f'{target}_known'] += value
                row['tokens_complete'] = tokens_complete
                data['token_requests_missing'] += not tokens_complete
                for name in SERVER_DURATIONS:
                    value = response.get(name)
                    seconds = value / 1e9 if _finite(value) else None
                    row[name.replace('_duration', '_seconds')] = seconds
                    if seconds is not None:
                        data['server_seconds'][name].append(seconds)
                requests.append(row)
        data['request_coverage_complete'] = (data['expected_calls'] is not None
                                             and data['expected_calls'] == data['request_records'])
        data['token_telemetry_complete'] = data['request_coverage_complete'] and data['token_requests_missing'] == 0
        data['tokens_known'] = data['prompt_tokens_known'] + data['completion_tokens_known']
        execution_rows.append({**identity, **{key: data[key] for key in EXECUTION_FIELDS},
                               'request_coverage_complete': data['request_coverage_complete'],
                               'observation_age_histogram': dict(sorted(Counter(data['observation_ages']).items()))})
        per_game_counts.extend({**identity, 'kind': kind, 'value': value, 'count': count}
                               for (kind, value), count in sorted(run_counts.items()))
    aggregates = []
    for (phase, arm, scope), values in sorted(groups.items()):
        row = {'phase': phase, 'arm': arm, 'native_scope': scope, 'runs': len(values),
               'runs_with_complete_request_coverage': sum(v['request_coverage_complete'] for v in values),
               'runs_with_complete_token_telemetry': sum(v['token_telemetry_complete'] for v in values)}
        for name in ('request_records', 'request_errors', 'prompt_tokens_known', 'completion_tokens_known',
                     'token_requests_missing', 'active_controller_ticks_observed', 'controller_ticks_observed',
                     'requested_actor_commands', 'suppressed_actor_commands', 'submitted_commands',
                     'accepted_commands', 'dispatch_records', 'tick_rows', 'incomplete_tick_rows'):
            row[name] = sum(v[name] for v in values)
        row['total_tokens_known'] = row['prompt_tokens_known'] + row['completion_tokens_known']
        row['dedup_actor_fraction'] = (row['suppressed_actor_commands'] / row['requested_actor_commands']
                                        if row['requested_actor_commands'] else None)
        row.update(_distribution([n for v in values for n in v['latencies']], 'request_wall_seconds'))
        row.update(_distribution([n for v in values for n in v['observation_ages']], 'observation_age_loops'))
        row['request_latency_missing'] = row['request_records'] - row['request_wall_seconds_samples']
        for name in SERVER_DURATIONS:
            samples = [n for v in values for n in v['server_seconds'][name]]
            label = name.replace('_duration', '_seconds')
            row[f'{label}_known_total'] = sum(samples)
            row[f'{label}_samples'] = len(samples)
            row[f'{label}_missing'] = row['request_records'] - len(samples)
        aggregates.append(row)
    count_rows = [{'phase': phase, 'arm': arm, 'native_scope': scope, 'kind': kind, 'value': value, 'count': count}
                  for (phase, arm, scope, kind, value), count in sorted(counts.items())]
    return {'requests': requests, 'telemetry': aggregates, 'counts': count_rows,
            'execution_by_game': execution_rows, 'counts_by_game': per_game_counts,
            'issues': issues, 'by_run': by_run}


def arm_results(study, analysis, telemetry):
    """Use an identical complete-block cohort for every plotted arm, including dense."""
    plan = json.loads((Path(study) / 'plan.json').read_text())
    arms = [a['id'] if isinstance(a, dict) else a for a in plan['arms']]
    complete = {b['block'] for b in analysis['blocks'] if b['complete']}
    results = []
    for arm in arms:
        runs = [r for r in analysis['runs'] if r['eligible'] and r['phase'] == 'evaluation'
                and r['block'] in complete and r['arm'] == arm]
        pairs = [p for p in analysis['pairs'] if p['status'] == 'paired'
                 and p['complete_block'] and p['arm'] == arm]
        row = {'arm': arm, 'label': LABELS.get(arm, arm), 'complete_blocks': len(runs),
               'planned_blocks': analysis['summary']['planned_evaluation_blocks']}
        for field in ('calls', 'total_tokens', 'active_controller_ticks', 'inference_seconds'):
            complete_metric = bool(runs) and all(r[field] is not None for r in runs)
            row[f'{field}_total'] = sum(r[field] for r in runs) if complete_metric else None
            row[f'{field}_mean'] = mean(r[field] for r in runs) if complete_metric else None
        known_tokens = [r['total_tokens_known'] for r in runs if r.get('total_tokens_known') is not None]
        row['total_tokens_known_from_summaries'] = sum(known_tokens) if known_tokens else None
        row['mean_friendly_losses'] = mean(r['casualties'] for r in runs) if runs else None
        row['mission_failure_rate'] = mean(r['mission_failure'] for r in runs) if runs else None
        row['calls_per_active_tick'] = (row['calls_total'] / row['active_controller_ticks_total'] if runs else None)
        token_runs = [telemetry['by_run'].get(r['run']) for r in runs]
        row['token_telemetry_complete'] = (bool(runs) and all(r['token_telemetry_complete'] for r in runs)
                                           and all(t and t['token_telemetry_complete'] for t in token_runs))
        row['tokens_known_from_requests'] = sum(t['tokens_known'] for t in token_runs if t) if runs else None
        row['tokens_missing_requests'] = sum(t['token_requests_missing'] for t in token_runs if t) if runs else None
        row['token_summary_matches_requests'] = (row['tokens_known_from_requests'] == row['total_tokens_total']
                                                if row['token_telemetry_complete'] else None)
        row['tokens_per_active_tick_known'] = (row['tokens_known_from_requests'] / row['active_controller_ticks_total']
                                              if runs and row['tokens_known_from_requests'] is not None else None)
        row['token_point_eligible'] = row['token_telemetry_complete'] and row['token_summary_matches_requests'] is True
        for name, key in (('casualty_harm_pairs', 'delta_casualties'),
                          ('mission_harm_pairs', 'delta_mission_failure')):
            row[name] = sum(p[key] > 0 for p in pairs) if pairs else 0 if arm == 'dense' and runs else None
        row['any_endpoint_harm_pairs'] = (sum(p['any_endpoint_worsened'] for p in pairs) if pairs
                                           else 0 if arm == 'dense' and runs else None)
        results.append(row)
    return results


def render_figure(results, output):
    """Optional plotting; missing outcomes or token telemetry never become zero points."""
    populated = [row for row in results if row['complete_blocks']]
    if not populated:
        return {'status': 'no_complete_evaluation_blocks', 'files': []}
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator, PercentFormatter
    except ImportError:
        return {'status': 'matplotlib_unavailable', 'files': []}
    colors = ['#263238', '#0072B2', '#56B4E9', '#009E73', '#D55E00', '#CC79A7', '#8B6F47']
    markers = ['o', 's', '^', 'D', 'P', 'X', 'v']
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': '#263238', 'text.color': '#263238',
                         'svg.hashsalt': 'sc2-budget', 'savefig.facecolor': 'white'}):
        fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8), gridspec_kw={'width_ratios': [1, 1, 1.1]})
        handles, labels = [], []
        for i, row in enumerate(populated):
            color, marker = colors[i % len(colors)], markers[i % len(markers)]
            handle = axes[0].scatter(row['calls_mean'], row['mean_friendly_losses'], s=75,
                                     color=color, marker=marker, edgecolors='white', linewidths=.7, zorder=3)
            if row['token_point_eligible']:
                axes[1].scatter(row['total_tokens_mean'], row['mission_failure_rate'], s=75,
                                color=color, marker=marker, edgecolors='white', linewidths=.7, zorder=3)
            handles.append(handle)
            labels.append(row['label'])
        axes[0].set(xlabel='Mean model calls per game', ylabel='Mean friendly Marines lost',
                    title='Calls and casualties', ylim=(-.08, 3.08))
        axes[1].set(xlabel='Mean observed tokens per game', ylabel='Mission failure rate',
                    title='Tokens and mission failures', ylim=(-.03, 1.03))
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        for ax in axes[:2]:
            ax.set_xlim(left=-.03 * max(ax.get_xlim()[1], 1))
            ax.grid(axis='both', color='#e5e7eb', linewidth=.7, zorder=0)
        controls = [r for r in populated if r['arm'] != 'dense']
        positions = list(range(len(controls)))
        axes[2].barh(positions, [r['any_endpoint_harm_pairs'] for r in controls],
                     color=[colors[populated.index(r) % len(colors)] for r in controls], height=.65)
        axes[2].set_yticks(positions, [r['label'] for r in controls])
        axes[2].invert_yaxis()
        for position, row in zip(positions, controls):
            axes[2].text(row['any_endpoint_harm_pairs'] + .07, position,
                         f"{row['any_endpoint_harm_pairs']}/{row['complete_blocks']}", va='center', fontsize=9)
        axes[2].set(title='Worse than every-tick querying', xlabel='More casualties or a new mission failure',
                    xlim=(0, max(1, populated[0]['complete_blocks']) * 1.17))
        axes[2].xaxis.set_major_locator(MaxNLocator(integer=True))
        axes[2].grid(axis='x', color='#e5e7eb', linewidth=.7)
        axes[2].set_axisbelow(True)
        n, planned = populated[0]['complete_blocks'], populated[0]['planned_blocks']
        fig.suptitle(QUESTION,
                     x=.04, ha='left', fontsize=14, weight='bold')
        fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, .04))
        missing_tokens = any(not r['token_point_eligible'] for r in populated)
        note = f'{n}/{planned} matched contexts; seven conditions; one fixed model. Pilot runs excluded. Zero observed harm does not establish equivalence.'
        if missing_tokens:
            note += ' Incomplete token points omitted.'
        fig.text(.04, .015, note, fontsize=8, color='#55616b')
        fig.subplots_adjust(left=.06, right=.98, top=.83, bottom=.29, wspace=.48)
        files = []
        for extension in ('svg', 'png'):
            path = Path(output) / f'budget_tradeoffs.{extension}'
            fig.savefig(path, dpi=300, metadata={'Date': None} if extension == 'svg' else {})
            files.append(path.name)
        plt.close(fig)
    return {'status': 'rendered', 'files': files, 'complete_blocks': n}


def export_budget(study_directory, output_directory, plots=False):
    study, output = Path(study_directory), Path(output_directory)
    if output.resolve() == study.resolve() or output.resolve().is_relative_to((study / 'games').resolve()):
        raise ValueError('Output must be separate from source study files and game directories')
    analysis = analyze(study)
    telemetry = collect_telemetry(study, analysis)
    results = arm_results(study, analysis, telemetry)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (('arm_results', results), ('telemetry_by_arm', telemetry['telemetry']),
                       ('request_telemetry', telemetry['requests']), ('choice_trigger_counts', telemetry['counts']),
                       ('execution_by_game', telemetry['execution_by_game']), ('counts_by_game', telemetry['counts_by_game'])):
        _write_csv(output / f'{name}.csv', rows)
    figure = render_figure(results, output) if plots else {'status': 'not_requested', 'files': []}
    report = {
        'schema_version': 1, 'plan_sha256': analysis['summary']['plan_sha256'],
        'complete_evaluation_blocks': analysis['summary']['complete_evaluation_blocks'],
        'planned_evaluation_blocks': analysis['summary']['planned_evaluation_blocks'],
        'figure': figure, 'telemetry_read_issues': telemetry['issues'],
        'notes': [
            'Outcome/cost points use the same all-arm-complete evaluation contexts; all pilots are excluded.',
            'Telemetry groups distinguish evaluation from pilot and valid native runs from invalid execution.',
            'Request latency is stopped-clock serving time. It does not estimate a causal effect of latency on real-time gameplay.',
            'Server duration fields are converted from nanoseconds to seconds and reported separately from request wall time.',
            'Token counts are known totals with completeness flags. Missing response telemetry is never treated as a known zero.',
            'Native accepted-command counts are acknowledgements, not proof that a requested action had its intended physical effect.',
            'Trigger reasons are multi-label counts; one tick may contribute several reasons.',
            'Per-game execution and choice/trigger counts retain source tick hashes for clone-only aggregate verification.',
            'Percentiles use linear interpolation at (n-1)*p. Zero-call controls have undefined latency, not zero latency.',
            'No confidence interval, equivalence conclusion or automatic best-arm selection is generated.',
        ],
    }
    (output / 'visualization_manifest.json').write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return {'manifest': report, 'arm_results': results, 'telemetry': telemetry['telemetry'],
            'requests': telemetry['requests'], 'counts': telemetry['counts'],
            'execution_by_game': telemetry['execution_by_game'], 'counts_by_game': telemetry['counts_by_game']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study_directory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plots', action='store_true')
    args = parser.parse_args()
    result = export_budget(args.study_directory, args.output, args.plots)
    print(json.dumps(result['manifest']['figure'], sort_keys=True))


if __name__ == '__main__':
    main()
