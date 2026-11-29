"""Offline execution qualification for a completed inference-budget panel.

No model, game, VM, subprocess, or network calls. Outcomes are checked for
internal consistency, never for winning or an improvement over another arm.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from .budget_checks import check_initial_state, check_panel_initial_states
from .contracts import Decision
from .persistent_executor import filter_decision
from .policies import ACTION_NAMES, baseline_choice, command_menu, serialize_decision
from .query_schedule import QuerySchedule
from .run_match import hold, parse_index_choice


QUESTION = 'How much VLM inference can we remove before friendly losses or mission failures increase?'
VLM_MODES = {'dense', 'periodic', 'event'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_text())


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inside(root, name):
    path = (root / name).resolve()
    _require(path.is_relative_to(root.resolve()), 'Artifact path escapes its run directory')
    return path


def _section(result, name, callback):
    try:
        callback()
    except (OSError, ValueError, TypeError, KeyError, IndexError, StopIteration) as exc:
        result['errors'].append({'check': name, 'error': f'{type(exc).__name__}: {exc}'})


def _expected_state(player):
    data = {key: player[key] for key in ('game_loop', 'bounds')}
    data.update(task=player.get('metadata', {}).get('task', {}),
                units=[{key: unit[key] for key in ('id', 'side', 'health', 'health_max', 'x', 'y')}
                       for unit in player['units']],
                allied_units=player.get('metadata', {}).get('allied_units', []))
    if 'own_orders' in player.get('metadata', {}):
        data['own_orders'] = player['metadata']['own_orders']
    return data


def _request(record, player, detail, plan, request_files, prompt_hashes):
    _require(record['player_id'] == detail['player_id'] and record['source_loop'] == player['game_loop'],
             'Request controller or source loop differs from its observation')
    _require(record['input_frame'] == player['frame'] and record['input_frame_sha256'] == player['frame_sha256'],
             'Request image differs from its source observation')
    _require(record['request_id'] in request_files and request_files[record['request_id']] == record,
             'Embedded request differs from its independently saved request record')
    for key, expected in [('model', plan['model']['name']), ('interface', 'index'),
                          ('observation_mode', 'image-and-state'), ('behavior_profile', 'none'),
                          ('realtime', False)]:
        _require(record.get(key) == expected, f'Request {key} differs from the frozen interface')
    options = {key: plan['model'][key] for key in ('temperature', 'seed', 'num_predict', 'num_ctx', 'num_thread')}
    _require(record['options'] == options, 'Request inference options differ from the plan')
    messages = record['messages_without_image_bytes']
    _require(len(messages) == 2 and [m['role'] for m in messages] == ['system', 'user'],
             'Unexpected model message structure')
    system_hash = hashlib.sha256(messages[0]['content'].encode()).hexdigest()
    _require(system_hash == record['system_prompt_sha256'], 'System prompt hash mismatch')
    prompt_hashes.add(system_hash)
    content = json.loads(messages[1]['content'])
    menu = command_menu(player)
    commands = {str(ACTION_NAMES.index(name)): {'name': name, 'description': value['description']}
                for name, value in menu.items()}
    _require(content == {'state': _expected_state(player), 'recent_decisions': [], 'commands': commands},
             'Request contains altered state, history, unavailable choices, or extra context')
    schema = {'type': 'object', 'properties': {'choice': {'type': 'integer',
              'enum': [ACTION_NAMES.index(name) for name in menu]}},
              'required': ['choice'], 'additionalProperties': False}
    _require(record['format_schema'] == schema, 'Request schema differs from the native action mask')
    duration = record['response_finished_monotonic'] - record['request_started_monotonic']
    _require(duration >= 0 and math.isclose(duration, record['wall_seconds'], abs_tol=1e-7),
             'Invalid host request duration')
    if record.get('error'):
        _require(record.get('selected_choice') is None, 'Rejected response retained a selected choice')
        expected = serialize_decision(hold(player, 'Model response rejected; hold living units.'))
    else:
        response = record['response']
        _require(response.get('done_reason') != 'length', 'Truncated response treated as valid')
        choice = parse_index_choice(response['message']['content'], menu)
        _require(choice == record['selected_choice'] == detail['choice'] and
                 ACTION_NAMES.index(choice) == record['selected_action_index'], 'Parsed choice mismatch')
        for key in ('prompt_eval_count', 'eval_count'):
            _require(type(response.get(key)) is int and response[key] >= 0, 'Missing valid token telemetry')
        expected = serialize_decision(menu[choice]['decision'])
    _require(record['decision'] == detail['selected_decision'] == expected,
             'Selected model decision does not match the parsed choice or documented fallback')


def _dispatch(detail, submitted, player, source, roster):
    _require(detail['player_id'] == player['logical_controller_id'], 'Dispatch controller mismatch')
    _require(detail['source_loop'] == detail['validation_loop'] == source and
             detail['observation_age_at_validation_loops'] == 0, 'Dispatch source/validation cadence mismatch')
    _require(detail.get('validation_error') is None, 'Native validation rejected a submitted decision')
    _require(detail['requested'] == submitted == detail['applied'], 'Native dispatch changed selected intent')
    by_id = {unit['id']: unit['tag'] for unit in player['units'] if unit['side'] == 'friendly'}
    tags = [[by_id[uid] for uid in command['unit_ids']] for command in submitted['actions']] if submitted else []
    _require(detail['owned_command_tags'] == tags and all(set(group) <= roster for group in tags),
             'Native command actors differ from the owning squad')
    count = len(tags)
    results = detail['engine_action_results']
    _require(detail['submitted_commands'] == count and len(results) == count and
             detail['accepted_commands'] == sum(result == 1 for result in results),
             'Native command acceptance counters disagree')
    _require(all(result == 1 for result in results), 'Native engine rejected a submitted command')
    if count:
        _require(detail['native_fully_accepted'] is True and
                 detail['status'] in ('accepted', 'fallback_submitted'), 'Unexpected submitted-command status')
    else:
        _require(detail['status'] == 'continued_without_command' and detail['native_fully_accepted'] is False,
                 'CONTINUE was classified as a submitted command')


def audit_game(directory, plan, context, arm, phase='pilot'):
    """Audit one saved game; failures remain evidence and cannot qualify."""
    directory = Path(directory)
    result = {'run': directory.name, 'context_id': context['context_id'], 'arm': arm['id'],
              'ok': False, 'errors': [], 'fingerprint': None, 'calls': 0, 'ticks': 0,
              'event_active_skips': 0, 'suppressed_actors': 0, 'model_errors': 0,
              'prompt_hashes': [], 'inference_seconds': 0., 'accepted_commands': 0}
    data = {}

    def initial():
        manifest = _read(directory / 'manifest.json')
        config = manifest['config']
        _require(manifest['question'] == plan['question'] == QUESTION, 'Game question mismatch')
        _require(config['phase'] == phase and config['block'] == context['context_id'] and config['arm'] == arm['id'],
                 'Game manifest does not identify the planned cell')
        _require(config['common'] == plan['common'] and config['arm_configuration'] == arm and
                 config['context'] == {k: v for k, v in context.items() if k != 'arm_order'},
                 'Game configuration differs from the frozen plan')
        events = _lines(directory / 'environment.jsonl')
        verification = check_initial_state(events, directory)
        _require(verification['ok'], 'Initial native verification failed: ' + str(verification['errors']))
        result['fingerprint'] = verification['fingerprint']
        saved = _read(directory / 'initial_verification.json')
        _require(saved['ok'] and saved['fingerprint'] == verification['fingerprint'] and
                 saved['canonical'] == verification['canonical'], 'Saved initial verification differs from native records')
        _require(_read(directory / 'initial_fingerprint.json')['sha256'] == verification['fingerprint'],
                 'Saved fingerprint does not match recomputed initial state')
        setup = next(row for row in events if row.get('type') == 'setup')
        _require(setup.get('realtime') is False, 'Native setup is not stepped')
        for key in ('seed', 'gap', 'layout', 'swap_sides'):
            _require(setup[key] == context[key], f'Native setup {key} differs from context')
        for key in ('map', 'camera_mode'):
            if key in plan['common']:
                _require(setup[key] == plan['common'][key], f'Native setup {key} differs from plan')
        _require(setup['health_profile'] == context['health'], 'Native health profile differs from context')
        canonical = verification['canonical']
        friends = [unit for squad in canonical['squads'] for unit in squad['units']]
        # Spawn slots are lower/middle/upper y, including staggered layouts.
        for label, units in [('friendly', friends), ('enemy', canonical['enemies']['units'])]:
            observed = [u['health'] for u in sorted(units, key=lambda unit: unit['y'])]
            _require(observed == context[f'expected_{label}_hp_by_spawn'], f'{label} initial HP differs from plan')
        states = [row for row in events if row.get('type') == 'state']
        _require(_read(directory / 'initial_state.json') ==
                 {key: value for key, value in states[0].items() if key != 'wall_monotonic'},
                 'Initial state copy differs from worker log')
        data.update(events=events, setup=setup, states=states, ticks=_lines(directory / 'ticks.jsonl'),
                    summary=_read(directory / 'summary.json'))

    _section(result, 'initial_state_and_plan', initial)
    if not data:
        return result

    def trajectory():
        states, ticks, setup = data['states'], data['ticks'], data['setup']
        _require(len(states) == len(ticks) + 1 and len(ticks) > 0, 'Missing or extra native state/tick records')
        native = {row['game_loop']: row for row in data['events'] if row.get('type') == 'visible_native_state'}
        dispatches = [row for row in data['events'] if row.get('type') == 'dispatch' and row.get('phase') == 'policy']
        _require(len(dispatches) == len(ticks), 'Missing or extra native policy dispatch records')
        host = [row['payload'] for row in _lines(directory / 'host_messages.jsonl') if row['payload'].get('op') == 'step']
        _require(len(host) == len(ticks), 'Host step count differs from tick records')
        rosters = [set(group) for group in setup['rosters']]
        enemies = set(setup['enemy_roster'])
        for index, state in enumerate(states):
            _require(state['index'] == index and len(state['players']) == 2, 'Native state indexing mismatch')
            _require(state['players'][0]['game_loop'] == state['players'][1]['game_loop'], 'Controller loops disagree')
            visible = {u['tag']: u for u in native[state['players'][0]['game_loop']]['units']}
            frame_hashes = []
            for i, player in enumerate(state['players']):
                _require(player['logical_controller_id'] == i + 1 and player['native_player_id'] == 1,
                         'Observation controller ownership changed')
                _require(player['metadata']['fog_disabled'] is False, 'Fog was disabled')
                for unit in player['units']:
                    allowed = rosters[i] if unit['side'] == 'friendly' else enemies
                    _require(unit['tag'] in allowed and unit['tag'] in visible, 'Observation exposes unowned or nonvisible units')
                    _require(all(unit[k] == visible[unit['tag']][k] for k in ('x', 'y', 'health', 'health_max')),
                             'Policy state differs from visible native units')
                _require(all(u.get('commandable') is False for u in player['metadata']['allied_units']),
                         'An allied unit became commandable')
                digest = _sha(_inside(directory, player['frame']))
                _require(digest == player['frame_sha256'], 'Observation frame hash mismatch')
                frame_hashes.append(digest)
            _require(len(set(frame_hashes)) == 1, 'Logical controllers received different shared-camera frames')
        request_files = {}
        for path in sorted((directory / 'model_requests').glob('*.json')):
            record = _read(path)
            _require(record['request_id'] not in request_files, 'Duplicate independently saved request ID')
            request_files[record['request_id']] = record
        prompts, seen_requests = set(), set()
        schedules = [QuerySchedule(arm['mode'], period=arm.get('period', 4),
                     max_silent_ticks=arm.get('max_silent_ticks', 4), damage_fraction=.25,
                     sparse_request_cap=arm.get('sparse_request_cap', 18)) for _ in range(2)] if arm['mode'] in VLM_MODES else None
        costs = Counter()
        accepted = [0, 0]
        continued = [0, 0]
        for tick, row in enumerate(ticks):
            before, after = states[tick], states[tick + 1]
            source = before['players'][0]['game_loop']
            _require(row['tick'] == tick and row.get('completed') is True, 'Incomplete or misindexed tick')
            _require(row['source_loop'] == source and row['next_loop'] == after['players'][0]['game_loop'] and
                     row['next_loop'] - source == plan['common']['step_mul'], 'Native stepped cadence differs from plan')
            _require(row['dispatch_results'] == after['dispatch_results'] == dispatches[tick]['players'],
                     'Host dispatch record differs from native worker evidence')
            _require(not any(row['action_errors']) and row['action_errors'] == after['action_errors'],
                     'Native asynchronous action error or telemetry mismatch')
            _require(row['terminal'] == after['terminal'], 'Terminal record mismatch')
            _require(len(row['controllers']) == 2 and len(row['dispatch_results']) == 2, 'Missing controller tick')
            payload = host[tick]
            _require(payload['phase'] == 'policy' and payload['source_loops'] == [source, source], 'Host source-loop mismatch')
            for i, detail in enumerate(row['controllers']):
                player = before['players'][i]
                active = any(u['side'] == 'friendly' and u['health'] > 0 for u in player['units'])
                _require(detail['player_id'] == i + 1 and detail['active'] == active, 'Active-controller accounting mismatch')
                _require(detail['input_frame'] == player['frame'] and detail['input_frame_sha256'] == player['frame_sha256'],
                         'Controller tick image mismatch')
                costs['active_controller_ticks'] += active
                record = detail.get('request')
                previous = before.get('dispatch_results', [None, None])[i]
                if schedules:
                    trigger = schedules[i].evaluate(player, tick, previous)
                    _require(detail['schedule'] == trigger and bool(record) == trigger['query'], 'Query schedule replay mismatch')
                    if active and arm['mode'] == 'event' and not record:
                        result['event_active_skips'] += 1
                    if record:
                        _request(record, player, detail, plan, request_files, prompts)
                        _require(record['request_id'] not in seen_requests, 'Duplicate model request ID in ticks')
                        seen_requests.add(record['request_id'])
                        decision = Decision.model_validate(record['decision']) if record['decision'] else None
                        schedules[i].record_query(player, tick, record.get('selected_choice'), decision)
                        costs['calls'] += 1
                        costs['model_errors'] += bool(record.get('error'))
                        costs['inference_seconds'] += record['wall_seconds']
                        costs['prompt_tokens'] += record.get('response', {}).get('prompt_eval_count', 0)
                        costs['completion_tokens'] += record.get('response', {}).get('eval_count', 0)
                    else:
                        _require(detail['selected_decision'] is None, 'Skipped query submitted a new decision')
                else:
                    _require(record is None, 'Zero-query control made a model request')
                    choice = baseline_choice('focus_fire', player) if active and arm['mode'] == 'focus_fire' else 'CONTINUE'
                    _require(detail['choice'] == choice and
                             detail['selected_decision'] == serialize_decision(command_menu(player)[choice]['decision']),
                             'Control arm differs from its declared policy')
                selected = Decision.model_validate(detail['selected_decision']) if detail['selected_decision'] else None
                filtered, audit = filter_decision(selected, player)
                submitted = serialize_decision(filtered)
                _require(detail['executor'] == audit and detail['submitted_decision'] == submitted,
                         'Observed-order suppression replay mismatch')
                costs['suppressed_actor_commands'] += audit['suppressed_actors']
                _require(payload['decisions'][i] == submitted, 'Host command differs from filtered decision')
                dispatch = row['dispatch_results'][i]
                _require(payload['request_ids'][i] == dispatch['request_id'] == (record['request_id'] if record else None),
                         'Dispatch is attached to the wrong model request')
                _require(payload['origins'][i] == dispatch['origin'], 'Dispatch origin mismatch')
                _dispatch(dispatch, submitted, player, source, rosters[i])
                accepted[i] += dispatch['accepted_commands']
                continued[i] += submitted is None
            result['ticks'] += 1
        _require(seen_requests == set(request_files), 'Saved model requests are missing from tick cost accounting')
        summary = data['summary']
        for key in ('calls', 'model_errors', 'prompt_tokens', 'completion_tokens', 'active_controller_ticks',
                    'inference_seconds', 'suppressed_actor_commands'):
            _require(math.isclose(summary[key], costs[key], abs_tol=1e-7), f'Summary {key} differs from raw ticks')
        _require(summary['ticks'] == len(ticks) and summary['game_loops'] ==
                 states[-1]['players'][0]['game_loop'] - states[0]['players'][0]['game_loop'], 'Summary time accounting mismatch')
        closed = summary['environment']
        _require(closed['accepted_policy_commands'] == accepted and closed['continued_policy_decisions'] == continued,
                 'Worker close counters differ from native dispatch records')
        _require(closed['enemy_action_commands_sent'] == 0 and closed['realtime'] is False,
                 'Native opponent commands or clock mode changed')
        result.update(calls=costs['calls'], model_errors=costs['model_errors'],
                      suppressed_actors=costs['suppressed_actor_commands'],
                      inference_seconds=costs['inference_seconds'], accepted_commands=sum(accepted),
                      prompt_hashes=sorted(prompts))

    _section(result, 'trajectory_requests_and_dispatch', trajectory)

    def completion():
        summary, states = data['summary'], data['states']
        _require(summary['status'] == 'completed' and not summary.get('execution_errors'), 'Game has unresolved execution or cleanup failure')
        terminal = states[-1]['terminal'] or {}
        _require(terminal.get('kind') in ('cooperative_elimination', 'game_time_limit'), 'Game lacks a declared native endpoint')
        elapsed = states[-1]['players'][0]['game_loop'] - states[0]['players'][0]['game_loop']
        horizon = math.ceil(plan['common']['game_seconds'] * 22.4)
        _require(len(data['ticks']) <= plan['common']['max_ticks'], 'Game exceeded its tick budget')
        _require(all(state.get('terminal') is None for state in states[:-1]), 'Play continued after a terminal state')
        if terminal['kind'] == 'game_time_limit':
            _require(horizon <= elapsed < horizon + plan['common']['step_mul'], 'Time limit differs from the common horizon')
        else:
            _require(elapsed < horizon, 'Elimination was not strictly before the common horizon')
        outcome = ('time_limit' if terminal['kind'] == 'game_time_limit' else
                   {'agents': 'victory', 'bot': 'defeat', None: 'draw'}[terminal.get('winner')])
        _require(summary['outcome'] == outcome, 'Summary outcome differs from native terminal record')
        _require(summary['friendly_survivors'] == terminal['alive_by_agent'] and
                 summary['friendly_deaths'] == [n - v for n, v in zip((2, 1), terminal['alive_by_agent'])] and
                 summary['enemy_confirmed_deaths'] == terminal['enemy_confirmed_dead'], 'Summary endpoint counts mismatch')
        _require(summary['termination'] == terminal['termination'] and summary['truncated'] == terminal['truncation'],
                 'Termination and truncation were conflated')
        _require(summary['initial_fingerprint'] == result['fingerprint'], 'Summary initial fingerprint mismatch')
        closed = summary['environment']
        _require(closed.get('replay_error') is None and closed['cooperative_outcome'] == terminal, 'Worker close endpoint or replay failure')
        if closed.get('replay'):
            _require(_sha(_inside(directory, closed['replay']['file'])) == closed['replay']['sha256'], 'Replay hash mismatch')

    _section(result, 'completion_and_cleanup', completion)
    result['ok'] = not result['errors']
    return result


def audit_campaign(directory, phase='pilot', expected_plan=None):
    """Return a qualification report, requiring every planned cell to complete.

    Incomplete/live folders return an unqualified inventory. Never select a
    successful retry or merge attempts. An external plan can additionally pin
    the exact original plan bytes recorded in the campaign manifest.
    """
    directory = Path(directory).resolve()
    result = {'schema_version': 1, 'question': QUESTION, 'phase': phase, 'directory': str(directory),
              'created_utc': datetime.now(timezone.utc).isoformat(), 'qualified': False,
              'status': 'unqualified', 'errors': [], 'games': [], 'planned_games': 0,
              'completed_games': 0, 'missing_cells': [], 'unexpected_runs': [], 'panel': None,
              'scope': 'Execution qualification only; no win threshold, tactical superiority or equivalence claim.',
              'clock_evidence': 'Actual native next-source loop increments plus stepped configuration. '
                                'Validation age uses cached stepped observations; it alone is not a fresh idle-clock measurement.',
              'visual_scope': 'Saved frame hashes and initial camera geometry; visual readability requires human review.'}
    data = {}

    def campaign():
        plan = _read(directory / 'plan.json')
        _require(plan['question'] == QUESTION and plan['common']['realtime'] is False, 'Frozen question or clock mode mismatch')
        manifest = _read(directory / 'manifest.json')
        _require(manifest['question'] == QUESTION and manifest['phase'] == phase, 'Campaign manifest mismatch')
        if expected_plan is not None:
            _require(plan == _read(Path(expected_plan)) and manifest['plan_sha256'] == _sha(Path(expected_plan)),
                     'Campaign differs from the externally frozen plan')
        result['saved_plan_sha256'] = _sha(directory / 'plan.json')
        result['source_sha256'] = manifest['source_sha256']
        _require(bool(manifest['source_sha256']), 'Missing source hashes')
        for name, digest in manifest['source_sha256'].items():
            _require(_sha(_inside(directory / 'source', name)) == digest, f'Source snapshot hash mismatch: {name}')
        # Replaying pure helpers is meaningful only for the versions that ran.
        for name in ('policies.py', 'persistent_executor.py', 'query_schedule.py', 'contracts.py', 'run_match.py', 'budget_checks.py'):
            _require(manifest['source_sha256'][name] == _sha(Path(__file__).parent / name),
                     f'Audit helper differs from campaign source: {name}')
        arms = {arm['id']: arm for arm in plan['arms']}
        _require(len(arms) == len(plan['arms']), 'Duplicate arm IDs')
        contexts = plan[phase]['contexts']
        _require(len({c['context_id'] for c in contexts}) == len(contexts), 'Duplicate context IDs')
        expected = {}
        for context in contexts:
            _require(len(context['arm_order']) == len(arms) and set(context['arm_order']) == set(arms), 'Context lacks exactly one of each arm')
            for arm_id in context['arm_order']:
                name = f"{phase}_{context['context_id']}_{arm_id}"
                expected[name] = (context, arms[arm_id])
        _require(len(expected) == plan[phase]['games'], 'Declared game count differs from planned cells')
        result['planned_games'] = len(expected)
        data.update(plan=plan, expected=expected, arms=arms)

    _section(result, 'frozen_plan_and_sources', campaign)
    if not data:
        return result
    plan = data['plan']

    def model():
        info = _read(directory / 'model.json')['cached_model']
        _require(info['digest'] == plan['model']['digest'], 'Cached model digest mismatch')
        preflight = _read(directory / 'model_preflight.json')
        _require(preflight['passed'] is True and preflight['model'] == plan['model']['name'] and
                 preflight['server_version']['version'] == plan['model']['server_version'], 'Model/server preflight mismatch')
        _require(len(preflight['checks']) == 2, 'Incomplete strict-schema preflight')
        for check, expected in zip(preflight['checks'], (1, 2)):
            value = json.loads(check['response']['message']['content'])
            _require(check['passed'] is True and check['expected'] == expected and
                     isinstance(value, dict) and set(value) == {'choice'} and
                     type(value['choice']) is int and value['choice'] == expected and
                     check['response'].get('done_reason') != 'length', 'Schema preflight response mismatch')
        _require(_read(directory / 'server_executable.json')['sha256'] == plan['model']['server_executable_sha256'],
                 'Model executable hash differs from plan')

    _section(result, 'model_preflight', model)
    games = directory / 'games'
    present = {path.name: path for path in games.iterdir() if path.is_dir()} if games.exists() else {}
    result['unexpected_runs'] = sorted(set(present) - set(data['expected']))
    panel_rows = []
    for name, (context, arm) in data['expected'].items():
        if name not in present:
            result['missing_cells'].append(name)
            continue
        game = audit_game(present[name], plan, context, arm, phase)
        result['games'].append(game)
        result['completed_games'] += game['ok']
        if game['fingerprint']:
            panel_rows.append({'panel_id': phase, 'context_id': context['context_id'],
                               'arm': arm['id'], 'fingerprint': game['fingerprint']})
    result['panel'] = check_panel_initial_states(panel_rows, data['arms'])
    prompts = {value for game in result['games'] for value in game['prompt_hashes']}
    result['system_prompt_hashes'] = sorted(prompts)
    if any(arm['mode'] in VLM_MODES for arm in data['arms'].values()) and len(prompts) != 1:
        result['errors'].append({'check': 'same_prompt', 'error': 'Expected exactly one shared system prompt hash'})
    result['event_active_skips'] = sum(game['event_active_skips'] for game in result['games'])
    if any(arm['mode'] == 'event' for arm in data['arms'].values()) and not result['event_active_skips']:
        result['errors'].append({'check': 'event_skips', 'error': 'No active event-scheduled query skip demonstrated'})

    def completion():
        summary = _read(directory / 'campaign_summary.json')
        _require(summary['status'] == 'completed' and summary.get('failure') is None and not summary.get('cleanup_errors'),
                 'Campaign has unresolved execution/cleanup failure or is incomplete')
        _require(summary['completed_games'] == result['planned_games'], 'Campaign count differs from complete planned panel')

    _section(result, 'campaign_completion', completion)
    result['qualified'] = (not result['errors'] and not result['missing_cells'] and not result['unexpected_runs'] and
                           result['completed_games'] == result['planned_games'] and result['panel']['ok'])
    result['status'] = 'qualified' if result['qualified'] else 'unqualified'
    result['audit_source_sha256'] = _sha(Path(__file__))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--phase', choices=('pilot', 'evaluation'), default='pilot')
    parser.add_argument('--plan', type=Path, help='Optional externally frozen original plan')
    parser.add_argument('--output', type=Path, help='Write report only when explicitly requested')
    args = parser.parse_args(argv)
    report = audit_campaign(args.directory, args.phase, args.plan)
    text = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end='')
    return 0 if report['qualified'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
