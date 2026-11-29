"""Bounded, stepped inference-budget evaluation. Default invocation only previews.

How much VLM inference can we remove before friendly losses or mission failures increase?
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import socket
import subprocess
import threading
import time

try:
    from . import run_match as model
    from .runtime import Runtime, add_runtime_arguments, remove_owned_container, snapshot_sources
    from .query_schedule import QuerySchedule
    from .persistent_executor import filter_decision
    from .policies import baseline_choice, command_menu, serialize_decision
except ImportError:
    import run_match as model
    from runtime import Runtime, add_runtime_arguments, remove_owned_container, snapshot_sources
    from query_schedule import QuerySchedule
    from persistent_executor import filter_decision
    from policies import baseline_choice, command_menu, serialize_decision

QUESTION = 'How much VLM inference can we remove before friendly losses or mission failures increase?'
ROOT = Path(__file__).resolve().parent


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def append(path, value):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False)+'\n')


def validate_plan(plan):
    if plan.get('question') != QUESTION:
        raise ValueError('Plan question differs from the registered question')
    common = plan['common']
    for name in ('step_mul', 'max_ticks', 'game_seconds'):
        value = common[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if common['max_ticks'] * common['step_mul'] < math.ceil(common['game_seconds'] * 22.4):
        raise ValueError('Tick cap ends before the declared game-time horizon')
    if common.get('realtime', False):
        raise ValueError('This study requires stepped execution')
    arms = plan['arms']
    if len({a['id'] for a in arms}) != len(arms):
        raise ValueError('Duplicate arm identifier')
    for arm in arms:
        if arm['mode'] not in ('dense', 'periodic', 'event', 'focus_fire', 'native'):
            raise ValueError('Unsupported study arm')
        if arm['mode'] in ('dense', 'periodic', 'event'):
            QuerySchedule(arm['mode'], period=arm.get('period', 4),
                          max_silent_ticks=arm.get('max_silent_ticks', 4),
                          sparse_request_cap=arm.get('sparse_request_cap', 18))
    return plan


def living_group_members(group_id):
    result = subprocess.run(['ps','-axo','pid=,pgid=,stat='], capture_output=True,
                            text=True, check=True, timeout=5)
    return [int(parts[0]) for line in result.stdout.splitlines()
            if len(parts := line.split()) == 3 and int(parts[1]) == group_id and not parts[2].startswith('Z')]


def terminate_group(process):
    """Terminate only the session this invocation created, including orphaned children."""
    if process is None:
        return
    # macOS reports EPERM for a group whose unreaped leader has exited.
    # Reap that leader first; any surviving children still retain its group ID.
    process.poll()
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        # A child can exit between poll() and killpg(). Reject a live group;
        # an absent/zombie-only group has no executable work left to stop.
        if living_group_members(process.pid):
            raise
        process.wait(timeout=5)
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    # The leader may have exited while a child is still present.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        if living_group_members(process.pid):
            raise
    process.wait(timeout=10)


def totals(records):
    requests = [v['request'] for row in records for v in row['controllers'] if v and v.get('request')]
    return {
        'calls': len(requests),
        'prompt_tokens': sum(r.get('response', {}).get('prompt_eval_count', 0) for r in requests),
        'completion_tokens': sum(r.get('response', {}).get('eval_count', 0) for r in requests),
        'inference_seconds': sum(r.get('wall_seconds', 0) for r in requests),
        'server_inference_seconds': sum(r.get('response', {}).get('total_duration', 0)/1e9 for r in requests),
        'active_controller_ticks': sum(v.get('active', False) for row in records for v in row['controllers'] if v),
        'suppressed_actor_commands': sum(v.get('executor', {}).get('suppressed_actors', 0)
                                          for row in records for v in row['controllers'] if v),
        'model_errors': sum(bool(r.get('error')) for r in requests),
        'token_telemetry_missing_calls': sum(not all(k in r.get('response', {})
            for k in ('prompt_eval_count','eval_count')) for r in requests),
    }


def final_summary(state, records, errors, started, fingerprint, environment=None):
    terminal = (state or {}).get('terminal') or {}
    survivors = terminal.get('alive_by_agent')
    if survivors is None and state:
        survivors = [sum(u['side']=='friendly' and u['health']>0 for u in p['units']) for p in state['players']]
    accepted_terminal = terminal.get('kind') in ('cooperative_elimination', 'game_time_limit')
    if terminal.get('kind') == 'game_time_limit':
        outcome = 'time_limit'
    else:
        outcome = {'agents': 'victory', 'bot': 'defeat', None: 'draw'}.get(terminal.get('winner'), 'draw')
    operational = {'model','operational_dispatch','operational_native_action'}
    execution_errors = [e for e in errors if e.get('stage') not in operational]
    return {
        'status': 'completed' if accepted_terminal and not execution_errors else 'execution_failed',
        'outcome': outcome if accepted_terminal else None,
        'friendly_survivors': survivors,
        'friendly_deaths': [n-v for n, v in zip((2, 1), survivors)] if survivors is not None else None,
        'enemy_confirmed_deaths': terminal.get('enemy_confirmed_dead'),
        'game_loops': (state['players'][0]['game_loop']-records[0]['source_loop']) if records and state else 0,
        'ticks': len(records), **totals(records), 'errors': errors, 'execution_errors': execution_errors,
        'truncated': not accepted_terminal or bool(terminal.get('truncation')),
        'termination': bool(terminal.get('termination')),
        'initial_fingerprint': fingerprint,
        'wall_seconds': time.monotonic()-started, 'finished_utc': utc(),
        'environment': environment,
    }


def run_game(runtime, source, output, plan, context, arm, phase, campaign_deadline, checks):
    common = plan['common']
    game_id = f"{phase}_{context['context_id']}_{arm['id']}"
    run = output/'games'/game_id
    run.mkdir(parents=True, exist_ok=False)
    config = {'arm': arm['id'], 'block': context['context_id'], 'phase': phase,
              'context': {k: v for k, v in context.items() if k not in ('arm_order',)},
              'common': common, 'arm_configuration': arm}
    save(run/'manifest.json', {'question': QUESTION, 'created_utc': utc(), 'config': config})
    started = time.monotonic()
    deadline = min(campaign_deadline, started+plan['runtime']['game_wall_seconds'])
    container = 'sc2-arena-budget-'+str(os.getpid())+'-'+str(time.monotonic_ns())
    args = ['--output', '/runs/games/'+game_id, '--seed', str(context['seed']),
            '--gap', str(context['gap']), '--layout', context['layout'], '--health', context['health'],
            '--game-seconds', str(common['game_seconds']), '--step-mul', str(common['step_mul']),
            '--camera-mode', common.get('camera_mode', 'fixed')]
    if context['swap_sides']:
        args.append('--swap-sides')
    command = runtime.native_command(container, source, output, '/arena/cooperative_worker.py', args, interactive=True)
    save(run/'launch.json', {'command': command, 'container': container})
    inbox = queue.Queue()
    process, reader = None, None
    records, errors, state, environment = [], [], None, None
    fingerprint = None
    worker_log = (run/'worker.log').open('w')
    io_log = (run/'host_messages.jsonl')

    def consume():
        try:
            for line in process.stdout:
                worker_log.write(line)
                worker_log.flush()
                if line.startswith('ARENA_JSON '):
                    try:
                        inbox.put(json.loads(line[len('ARENA_JSON '):]))
                    except Exception as exc:
                        inbox.put({'type': 'error', 'error': f'Invalid worker JSON: {exc}'})
        finally:
            inbox.put({'type': 'error', 'error': 'Worker stdout closed'})

    def exchange(payload, limit=deadline):
        append(io_log, {'at_utc': utc(), 'monotonic': time.monotonic(), 'payload': payload})
        process.stdin.write(json.dumps(payload)+'\n')
        process.stdin.flush()
        return model.receive_worker_message(inbox, limit)

    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1,
                                   env=runtime.environment, start_new_session=True)
        reader = threading.Thread(target=consume, daemon=True)
        reader.start()
        state = model.receive_worker_message(inbox, min(deadline, started+180))
        if state['type'] != 'state':
            raise RuntimeError('Worker closed before initial state')
        events = [json.loads(line) for line in (run/'environment.jsonl').read_text().splitlines()]
        verification = checks.check_initial_state(events, frame_dir=run)
        save(run/'initial_verification.json', verification)
        if not verification['ok']:
            raise RuntimeError('Initial native state verification failed: '+str(verification['errors']))
        fingerprint = verification['fingerprint']
        save(run/'initial_state.json', state)
        save(run/'initial_fingerprint.json', {'sha256': fingerprint})
        schedules = [QuerySchedule(arm['mode'], period=arm.get('period', 4),
                                   max_silent_ticks=arm.get('max_silent_ticks', 4),
                                   damage_fraction=.25, sparse_request_cap=arm.get('sparse_request_cap', 18))
                     for _ in range(2)] if arm['mode'] in ('dense', 'periodic', 'event') else None
        consecutive_errors = 0
        for tick in range(common['max_ticks']):
            if state.get('terminal'):
                break
            if time.monotonic()+130 > deadline:
                raise TimeoutError('Insufficient wall-time reserve for two bounded model requests and cleanup')
            row = {'tick': tick, 'source_loop': state['players'][0]['game_loop'], 'started_monotonic': time.monotonic(),
                   'controllers': [None, None], 'completed':False}
            records.append(row)
            if any(p['game_loop']!=row['source_loop'] for p in state['players']):
                raise RuntimeError('Controller observations disagree on the stepped game loop')
            decisions, origins, requests = [None, None], ['scheduler_continue']*2, [None, None]
            previous = {p['player_id']: p for p in state.get('dispatch_results', [])}
            # Balance sequential inference order; the game waits for both responses.
            order = (0, 1) if context.get('controller_order', 0) == 0 else (1, 0)
            for i in order:
                player = state['players'][i]
                active = any(u['side']=='friendly' and u['health']>0 for u in player['units'])
                detail = {'player_id': i+1, 'active': active, 'input_frame': player['frame'],
                          'input_frame_sha256': player['frame_sha256'], 'request': None}
                row['controllers'][i] = detail
                decision = None
                if schedules:
                    trigger = schedules[i].evaluate(player, tick, previous.get(i+1))
                    detail['schedule'] = trigger
                    if trigger['query']:
                        requests[i] = f'{game_id}-t{tick}-p{i+1}'
                        decision, record = model.infer(player, [], run, i, interface='index',
                            request_id=requests[i], model_seed=plan['model']['seed'],
                            observation_mode='image-and-state', profile='none', realtime=False)
                        detail['request'] = record
                        detail['choice'] = record.get('selected_choice')
                        schedules[i].record_query(player, tick, record.get('selected_choice'), decision)
                        origins[i] = 'format_fallback' if record.get('error') else 'ollama'
                        if record.get('error'):
                            errors.append({'stage': 'model', 'tick': tick, 'player': i+1, 'error': record['error']})
                            consecutive_errors += 1
                        else:
                            consecutive_errors = 0
                elif active and arm['mode']=='focus_fire':
                    detail['choice'] = baseline_choice('focus_fire', player)
                    decision = command_menu(player)[detail['choice']]['decision']
                    origins[i] = 'focus_fire'
                else:
                    detail['choice'] = 'CONTINUE'
                    origins[i] = 'native_continue'
                detail['selected_decision'] = serialize_decision(decision)
                filtered, audit = filter_decision(decision, player)
                detail['executor'] = audit
                decisions[i] = serialize_decision(filtered)
                detail['submitted_decision'] = decisions[i]
            row['controller_seconds'] = time.monotonic()-row['started_monotonic']
            payload = {'op': 'step', 'phase': 'policy', 'decisions': decisions,
                       'source_loops': [p['game_loop'] for p in state['players']],
                       'origins': origins, 'request_ids': requests}
            dispatch_started = time.monotonic()
            updated = exchange(payload)
            row['worker_exchange_seconds'] = time.monotonic()-dispatch_started
            row['next_loop'] = updated['players'][0]['game_loop']
            row['dispatch_results'] = updated.get('dispatch_results', [])
            row['action_errors'] = updated.get('action_errors', [])
            row['terminal'] = updated.get('terminal')
            if (row['next_loop']-row['source_loop'] != common['step_mul'] or
                    any(p['game_loop']!=row['next_loop'] for p in updated['players'])):
                raise RuntimeError('Native stepped cadence differs from the frozen plan')
            for dispatch in row['dispatch_results']:
                if (dispatch.get('validation_error') or dispatch.get('status') in ('engine_rejected', 'partially_accepted') or
                        (dispatch.get('submitted_commands', 0)>0 and dispatch.get('native_fully_accepted') is False)):
                    errors.append({'stage': 'operational_dispatch', 'tick': tick, 'detail': dispatch})
            if any(row['action_errors']):
                errors.append({'stage': 'operational_native_action', 'tick': tick, 'detail': row['action_errors']})
            row['completed'] = True
            append(run/'ticks.jsonl', row)
            state = updated
            if consecutive_errors >= 3:
                raise RuntimeError('Three consecutive model failures')
        if not state.get('terminal'):
            raise RuntimeError('Tick bound reached without the declared game-time result')
    except Exception as exc:
        errors.append({'stage': 'game', 'error': f'{type(exc).__name__}: {exc}'})
    finally:
        if records and not records[-1]['completed']:
            append(run/'ticks.jsonl', records[-1])
        if process is not None and process.poll() is None:
            try:
                environment = exchange({'op': 'close'}, time.monotonic()+45)
                if environment['type'] != 'closed':
                    raise RuntimeError('Expected final worker cleanup record')
                if environment.get('replay_error'):
                    errors.append({'stage': 'replay', 'error': environment['replay_error']})
            except Exception as exc:
                errors.append({'stage': 'worker_close', 'error': str(exc)})
        # Let Docker finish its --rm shutdown before racing it with docker rm.
        # Forced removal remains bounded cleanup for a client that does not exit.
        if process is not None:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
        try:
            remove_owned_container(container, runtime.environment, runtime.context)
        except Exception as exc:
            errors.append({'stage': 'container_cleanup', 'error': str(exc)})
        try:
            terminate_group(process)
        except Exception as exc:
            errors.append({'stage': 'process_cleanup', 'error': str(exc)})
        if reader:
            reader.join(timeout=5)
            if reader.is_alive():
                errors.append({'stage':'reader_cleanup','error':'Worker log reader did not exit'})
        worker_log.close()
    result = final_summary(state, records, errors, started, fingerprint, environment)
    save(run/'summary.json', result)
    return result


def start_model(output, plan, binary='ollama'):
    model.MODEL = plan['model']['name']
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', model.PORT))
    executable = shutil.which(binary)
    if not executable:
        raise RuntimeError('Ollama is not installed')
    binary_hash = hashlib.sha256(Path(executable).read_bytes()).hexdigest()
    if plan['model'].get('server_executable_sha256') not in (None, binary_hash):
        raise RuntimeError('Model server executable differs from the frozen plan')
    save(output/'server_executable.json',{'path':executable,'sha256':binary_hash})
    environment = {k:v for k,v in os.environ.items() if k in
                   ('PATH','HOME','TMPDIR','LANG','USER','LOGNAME','OLLAMA_MODELS')}
    environment.update(OLLAMA_HOST=f'127.0.0.1:{model.PORT}', OLLAMA_NO_CLOUD='1',
                       OLLAMA_NUM_PARALLEL='1', OLLAMA_MAX_LOADED_MODELS='1',
                       OLLAMA_MAX_QUEUE='2', OLLAMA_CONTEXT_LENGTH='8192')
    log = (output/'model_server.log').open('w')
    server = subprocess.Popen(['nice','-n','10',executable,'serve'],env=environment,
                              stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        deadline = time.monotonic()+30
        while True:
            try:
                tags = model.local_request('/api/tags',timeout=2)
                break
            except Exception:
                if server.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError('Owned model server failed to start')
                time.sleep(.5)
        info = next((m for m in tags.get('models',[]) if m['name']==model.MODEL),None)
        if info is None:
            raise RuntimeError('Required model is not cached; no weights will be downloaded')
        model.verify_model_digest(info,plan['model']['digest'])
        shown = model.local_request('/api/show', {'model':model.MODEL},timeout=10)
        if 'vision' not in shown.get('capabilities',[]):
            raise RuntimeError('Cached model does not declare vision capability')
        save(output/'model.json', {'cached_model':info,'details':shown})
        warm_started = time.monotonic()
        warm = model.local_request('/api/generate', {'model':model.MODEL,'prompt':'','stream':False,
                                     'keep_alive':'30m'},timeout=120)
        save(output/'model_warmup.json',{'wall_seconds':time.monotonic()-warm_started,'response':warm})
        preflight = model.verify_model_format(output)
        if (plan['model'].get('server_version') and
                preflight['server_version'].get('version')!=plan['model']['server_version']):
            raise RuntimeError('Model server version differs from the frozen plan')
        return server, log
    except Exception:
        terminate_group(server)
        log.close()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('pilot','evaluation'), default='pilot')
    parser.add_argument('--deadline-utc', help='Shared campaign deadline as an ISO UTC timestamp')
    parser.add_argument('--ollama-binary', default='ollama', help='Existing local model-server executable')
    parser.add_argument('--launch-game', action='store_true')
    add_runtime_arguments(parser)
    args = parser.parse_args(argv)
    plan = validate_plan(json.loads(args.plan.read_text()))
    contexts = plan[args.phase]['contexts']
    print(json.dumps({'question': QUESTION, 'phase':args.phase,'contexts':len(contexts),
                      'games':sum(len(c['arm_order']) for c in contexts),
                      'launch_game':args.launch_game,'output':str(args.output)},indent=2),flush=True)
    if not args.launch_game:
        return 0
    try:
        from . import budget_checks as checks
    except ImportError:
        import budget_checks as checks
    runtime = Runtime(args)
    runtime.validate()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output/'source'
    source.mkdir()
    source_hashes = snapshot_sources(ROOT,source)
    save(output/'plan.json',plan)
    save(output/'manifest.json',{'question':QUESTION,'started_utc':utc(),'phase':args.phase,
         'source_sha256':source_hashes,'plan_sha256':hashlib.sha256(args.plan.read_bytes()).hexdigest(),
         'runtime':runtime.describe(),'invocation':vars(args)|{'plan':str(args.plan),'output':str(args.output)}})
    started = time.monotonic()
    deadline = started+plan['runtime']['campaign_wall_seconds']
    if args.deadline_utc:
        absolute = datetime.fromisoformat(args.deadline_utc)
        if absolute.tzinfo is None:
            raise ValueError('--deadline-utc must include its timezone')
        deadline = min(deadline, started+(absolute-datetime.now(timezone.utc)).total_seconds())
    deadline -= plan['runtime'].get('packaging_reserve_seconds', 0)
    server, server_log, cleanup_errors, completed = None, None, [], []
    failure = None
    try:
        append(output/'resources.jsonl',checks.resource_snapshot(output))
        guard = checks.resource_guard(checks.resource_snapshot(output), min_disk_free_gib=8)
        if not guard['ok']:
            raise RuntimeError(str(guard['errors']))
        server, server_log = start_model(output,plan,args.ollama_binary)
        image = runtime.start(output)
        save(output/'native_runtime.json',{'image_id':image,'initial_vm_status':runtime.initial_vm_status,
                                         'vm_started':runtime.vm_started})
        arms = {a['id']:a for a in plan['arms']}
        for context in contexts:
            if time.monotonic()+len(context['arm_order'])*plan['runtime']['game_wall_seconds']>deadline:
                raise TimeoutError('Insufficient reserved time for the complete next block')
            fingerprint = None
            for arm_id in context['arm_order']:
                if time.monotonic()+plan['runtime']['game_wall_seconds']>deadline:
                    raise TimeoutError('Campaign wall limit; remaining planned games are unrun')
                snapshot = checks.resource_snapshot(output, owned_pids=(server.pid,))
                append(output/'resources.jsonl',snapshot)
                guard = checks.resource_guard(snapshot, min_disk_free_gib=8)
                if not guard['ok']:
                    raise RuntimeError(str(guard['errors']))
                result = run_game(runtime,source,output,plan,context,arms[arm_id],args.phase,deadline,checks)
                row = {'phase':args.phase,'block':context['context_id'],'arm':arm_id,**result}
                completed.append(row)
                append(output/'progress.jsonl',row)
                print(json.dumps({k:row[k] for k in ('phase','block','arm','status','outcome','calls','friendly_deaths','wall_seconds')}),flush=True)
                if result['status']!='completed':
                    raise RuntimeError('Execution failure; stop for review without replacing the failed game')
                if fingerprint is None:
                    fingerprint = result['initial_fingerprint']
                elif result['initial_fingerprint'] != fingerprint:
                    raise RuntimeError('Matched starting states differ; stop before further outcomes')
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
    finally:
        try:
            terminate_group(server)
        except Exception as exc:
            cleanup_errors.append({'resource':'model_server','error':str(exc)})
        if server_log:
            server_log.close()
        cleanup_errors.extend(runtime.close(output))
        save(output/'campaign_summary.json',{'question':QUESTION,'finished_utc':utc(),
             'elapsed_seconds':time.monotonic()-started,'completed_games':len(completed),
             'failure':failure,'cleanup_errors':cleanup_errors,'vm_stopped':runtime.vm_stopped,
             'status':'completed' if failure is None and not cleanup_errors else 'stopped'})
    if failure or cleanup_errors:
        print(json.dumps({'failure':failure,'cleanup_errors':cleanup_errors}),flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
