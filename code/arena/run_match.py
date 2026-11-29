"""Bounded SC2 combat with scripted or local vision-language controllers.

--launch-game starts headless SC2 clients through Docker.
--policy ollama uses only already-cached local vision weights. No paid API route.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent / 'runs'
try:
    from .contracts import Decision, Command
    from .policies import BASELINES, ACTION_NAMES, command_menu, baseline_choice, serialize_decision
    from .runtime import Runtime, add_runtime_arguments, remove_owned_container, snapshot_sources
except ImportError:
    from contracts import Decision, Command
    from policies import BASELINES, ACTION_NAMES, command_menu, baseline_choice, serialize_decision
    from runtime import Runtime, add_runtime_arguments, remove_owned_container, snapshot_sources

PORT = 11438
MODEL = 'gemma4:latest'
MAX_CONSECUTIVE_MODEL_ERRORS = 3
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SYSTEM = '''Control your Marines in this StarCraft II duel. Your native RGB screenshot
and your own visible unit state are provided. Control only friendly f-identifiers listed in that state;
enemy identifiers e1, e2, e3 are attack targets, never acting units. Identifiers persist.
Defeat the enemy Marines. Return one JSON object with actions and a short reason.
Each action has action (ATTACK, MOVE, RETREAT or HOLD), unit_ids (friendly IDs),
target_id (enemy ID only for ATTACK, otherwise null), x and y (numbers for MOVE,
otherwise null). World x increases right and y up. A unit gets at most one command.
Use only living units and visible enemies from the current state. No markdown.
Keep the reason to one short sentence. Do not include private reasoning.'''


def terminal_status(state):
    terminal = state.get('terminal')
    if not terminal:return None
    return {'duel_elimination':'duel_completed',
            'cooperative_elimination':'cooperative_completed'}.get(terminal['kind'],terminal['kind'])


def receive_worker_message(inbox, deadline, clock=time.monotonic):
    remaining = deadline-clock()
    if remaining<=0:raise TimeoutError('Wall-time limit waiting for SC2 worker')
    try:
        message = inbox.get(timeout=remaining)
    except queue.Empty as exc:
        raise TimeoutError('Wall-time limit waiting for SC2 worker') from exc
    if message['type'] not in ('state','closed'):raise RuntimeError(str(message))
    return message


def verify_model_digest(model_info, expected):
    digest = model_info.get('digest', '')
    if not isinstance(digest, str) or not digest:
        raise RuntimeError('Cached model has no recorded digest')
    if expected and digest.removeprefix('sha256:') != expected.removeprefix('sha256:'):
        raise RuntimeError('Cached model digest differs from --expected-model-digest')
    return digest


def local_request(path, payload=None, timeout=60):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f'http://127.0.0.1:{PORT}'+path,data=data,
                                     headers={'Content-Type':'application/json'})
    with OPENER.open(request,timeout=timeout) as response:
        return json.load(response)


def verify_model_format(run_dir):
    """Check the server's schema constraint before launching the game worker."""
    record = {'model': MODEL, 'server_version': None, 'checks': [], 'passed': False,
              'scope': 'Schema enforcement only; instruction following and policy behavior are untested.'}
    try:
        record['server_version'] = local_request('/api/version', timeout=5)
        for expected in (1, 2):
            payload = {'model': MODEL, 'stream': False, 'think': False,
                       'messages': [{'role': 'user', 'content': 'Return exactly {"choice": 7}.'}],
                       'format': {'type': 'object', 'properties': {'choice': {'type': 'integer', 'enum': [expected]}},
                                  'required': ['choice'], 'additionalProperties': False},
                       'options': {'temperature': 0, 'seed': 1729, 'num_predict': 16, 'num_ctx': 8192},
                       'keep_alive': '5m'}
            check = {'request': payload, 'expected': expected, 'passed': False}
            record['checks'].append(check)
            response = local_request('/api/chat', payload, timeout=60)
            check['response'] = response
            value = json.loads(response.get('message', {}).get('content', ''))
            check['passed'] = (response.get('done_reason') != 'length' and isinstance(value, dict)
                               and set(value) == {'choice'} and type(value['choice']) is int
                               and value['choice'] == expected)
            if not check['passed']:
                raise ValueError('Server returned a value outside the requested JSON schema')
        record['passed'] = True
    except Exception as exc:
        record['error'] = f'{type(exc).__name__}: {exc}'
        raise RuntimeError('Model format check failed; inspect model_preflight.json before running a match') from exc
    finally:
        (run_dir/'model_preflight.json').write_text(json.dumps(record, indent=2)+'\n')
    return record


def scripted(state):
    friendly = [u for u in state['units'] if u['side']=='friendly']
    enemies = [u for u in state['units'] if u['side']=='enemy']
    target = min(enemies,key=lambda u:(u['health'],u['id']))['id'] if enemies else None
    return Decision(actions=[Command(action='ATTACK' if target else 'HOLD',
                    unit_ids=[u['id'] for u in friendly],target_id=target,x=None,y=None)],
                    reason='Focus fire on the weakest visible enemy.' if target else 'No visible target.')


def strip_optional_fence(text):
    # Accept only a single complete optional Markdown code fence, never extract
    # arbitrary JSON from prose or invent an action after a malformed response.
    if not isinstance(text,str):raise ValueError('Model response must be text')
    content = text.strip()
    if content.startswith('```') and content.endswith('```'):
        if '\n' not in content:raise ValueError('Incomplete code fence')
        first,content = content.split('\n',1)
        if first.strip() not in ('```','```json'):raise ValueError('Unknown fence')
        content = content[:-3].strip()
    return content


def parse_decision(text):
    return Decision.model_validate_json(strip_optional_fence(text))


def parse_menu_choice(text, menu):
    value = json.loads(strip_optional_fence(text))
    if (not isinstance(value,dict) or set(value)!={'choice'} or
            not isinstance(value['choice'],str) or value['choice'] not in menu):
        raise ValueError('Invalid command choice')
    return value['choice']


def parse_index_choice(text, menu):
    value=json.loads(strip_optional_fence(text))
    if not isinstance(value,dict) or set(value)!={'choice'} or type(value['choice']) is not int:
        raise ValueError('choice must be exactly one listed integer action index')
    index=value['choice']
    if not 0<=index<len(ACTION_NAMES) or ACTION_NAMES[index] not in menu:
        raise ValueError('Action index is masked or outside the fixed action space')
    return ACTION_NAMES[index]


def hold(state, reason):
    actors = [u['id'] for u in state['units'] if u['side']=='friendly' and u['health']>0]
    return (Decision(actions=[Command(action='HOLD',unit_ids=actors,
                    target_id=None,x=None,y=None)],reason=reason) if actors else None)


def prompt_version(cooperative, interface):
    return 'cooperative_squad_v3' if cooperative else (
        'tactical_index_v3' if interface=='index' else 'tactical_task_v4')


def infer(state, history, run_dir, index, interface='commands', request_id=None,
          model_seed=1729, observation_mode='image-and-state', profile='balanced', *, realtime=False):
    image_path = run_dir/state['frame']
    image_bytes = image_path.read_bytes()
    if hashlib.sha256(image_bytes).hexdigest()!=state['frame_sha256']:
        raise RuntimeError('Input frame changed')
    menu = command_menu(state) if interface in ('menu','index') else None
    system = SYSTEM
    cooperative = state.get('metadata',{}).get('scenario') == 'cooperative'
    schema = Decision.model_json_schema()
    model_state = state
    if menu is not None:
        system = ('You control the friendly Marines in a StarCraft II duel. Use the native screenshot '
                  'and visible unit state to defeat the enemy Marines. Select one of the listed commands. '
                  'Fight in the central combat area described by the public rally point. '
                  'If no enemy is visible, use movement to search near that point. '
                  'ATTACK orders automatically approach a visible target and fire when in range. '
                  'CONTINUE keeps existing orders; HOLD stops movement and only fires at enemies in range. '
                  'World x increases right and y up. '
                  'Reply only as JSON with a choice field. No explanation.')
        schema = {'type':'object','properties':{'choice':{'type':'string','enum':list(menu)}},
                  'required':['choice'],'additionalProperties':False}
        model_state = {'game_loop':state['game_loop'],'bounds':state['bounds'],
                       'task':state.get('metadata',{}).get('task',{}),
                       'units':[{k:u[k] for k in ('id','side','health','health_max','x','y')} for u in state['units']]}
        if cooperative:
            model_state['allied_units'] = state.get('metadata',{}).get('allied_units',[])
        if 'own_orders' in state.get('metadata',{}):
            model_state['own_orders'] = state['metadata']['own_orders']
            system += (' Current own_orders list each owned unit\'s native orders: '
                       'ability 23 attacks target_id, 16 moves to x,y, 18 holds position. '
                       'An empty list means that unit has no persistent order. '
                       'CONTINUE preserves the current orders without resubmitting them.')
        if interface=='index':
            schema={'type':'object','properties':{'choice':{'type':'integer',
                    'enum':[ACTION_NAMES.index(name) for name in menu]}},
                    'required':['choice'],'additionalProperties':False}
            system += (' The choice value must be an integer copied from the available command keys. '
                       'Return the numeric key, never an action name. Unlisted action indices are unavailable.')
    system += (' The game continues while you decide.' if realtime else
               ' The simulation waits for both controllers to choose, then advances one step.')
    if cooperative:
        system = system.replace('duel','cooperative tactical scenario')
        system += (' You and another controller share one team and the native camera. '
                   'Only friendly f-identifiers belong to your assigned squad. Allied a-identifiers '
                   'are your teammate\'s units; you cannot command or attack them. '
                   'Both squads win or lose together against the built-in Easy opponent. '
                   'A defeated squad is not a team defeat while its teammate remains alive.')
    if profile not in ('none','balanced','aggressive','cautious'):
        raise ValueError('Unknown behavior profile')
    profile_text = {'none':'','balanced':'Balance engagement and unit preservation.',
                    'aggressive':'Advance and engage visible enemies promptly; favor attacking over waiting.',
                    'cautious':'Preserve damaged units and use retreat when needed; avoid exposing damaged Marines.'}[profile]
    if profile!='none':system += ' Behavior instruction: '+profile_text
    available=({str(ACTION_NAMES.index(k)):{'name':k,'description':v['description']} for k,v in menu.items()}
               if interface=='index' else {k:v['description'] for k,v in menu.items()} if menu else None)
    content = json.dumps({'state':model_state,'recent_decisions':history[-2:],
                          **({'commands':available} if menu else {})})
    if observation_mode=='state-only':system=system.replace('native screenshot and ', '').replace('native RGB screenshot\nand ', '')
    message = {'role':'user','content':content}
    if observation_mode=='image-and-state':message['images']=[base64.b64encode(image_bytes).decode()]
    payload = {'model':MODEL,'stream':False,'think':False,'format':schema,
               'messages':[{'role':'system','content':system},
                           message],
               'options':{'temperature':0,'seed':model_seed,'num_predict':32 if menu else 256,'num_ctx':8192,'num_thread':4},
               'keep_alive':'5m'}
    start = time.monotonic()
    record = {'policy':'ollama','player_id':index+1,'model':MODEL,'source_loop':state['game_loop'],
              'request_id':request_id,'request_started_monotonic':start,
              'input_frame':state['frame'],'input_frame_sha256':state['frame_sha256'],
              'observation_mode':observation_mode,
              'interface':interface,'format_schema':schema,'realtime':realtime,
              'prompt_version':prompt_version(cooperative, interface),
              'system_prompt_sha256':hashlib.sha256(system.encode()).hexdigest(),
              'behavior_profile':profile,
              'messages_without_image_bytes':[{'role':'system','content':system},{'role':'user','content':content}],
              'options':payload['options'],'error':None}
    try:
        response = local_request('/api/chat',payload,timeout=60)
        record['response'] = response
        if response.get('done_reason')=='length':raise ValueError('Truncated model response')
        output = response.get('message',{}).get('content','')
        if menu is None:
            decision = parse_decision(output)
        else:
            choice = parse_index_choice(output,menu) if interface=='index' else parse_menu_choice(output,menu)
            decision = menu[choice]['decision']
            record['selected_choice'] = choice
            record['selected_action_index'] = ACTION_NAMES.index(choice)
    except Exception as exc:
        record['error'] = f'{type(exc).__name__}: {exc}'
        decision = hold(state,'Model response rejected; hold living units.')
    record['response_finished_monotonic'] = time.monotonic()
    record['wall_seconds'] = record['response_finished_monotonic']-start
    record['decision'] = serialize_decision(decision)
    # Preserve every response before dispatch, including failed/late requests.
    request_dir = run_dir/'model_requests'
    request_dir.mkdir(exist_ok=True)
    (request_dir/f'p{index+1}_{state["game_loop"]}_{time.monotonic_ns()}.json').write_text(
        json.dumps(record,indent=2)+'\n')
    return decision,record


def check_realtime_clock(state, seconds, exchange, *, clock=time.monotonic, sleep=time.sleep):
    """Observe after an optional idle interval; never replace active orders."""
    before = [p['game_loop'] for p in state['players']]
    started = clock()
    sleep(seconds)
    updated = exchange({'op':'observe'})
    return updated, {'requested_idle_wall_seconds':seconds,
        'wall_seconds':clock()-started, 'before_loops':before,
        'after_loops':[p['game_loop'] for p in updated['players']]}


def run_independent(state, *, decide, exchange, on_result, max_decisions,
                    deadline, reserve_seconds, poll_seconds=1.0, clock=time.monotonic,
                    player_order=(0,1)):
    """One in-flight request per player; consume responses in completion order.

    Only the caller thread exchanges messages with the game worker. A ready
    reply can dispatch while the other inference is pending; worker RPCs remain
    serialized and backend capacity can still delay inference. Polling observes
    the real-time game without issuing either player's commands.
    Stop when either player's request budget is exhausted, rather than leaving
    that player unable to respond while its opponent keeps making decisions.
    Started requests are drained after stopping so their responses are logged;
    no request starts without the same bounded-call reserve as barrier mode.
    """
    ready = queue.Queue()
    pending = {}
    started, completed, errors, discarded = [0,0], [0,0], [0,0], [0,0]
    status = terminal_status(state)
    budget_exhausted_player = None
    def active(index):
        units = state['players'][index].get('units')
        return units is None or any(u['side']=='friendly' and u['health']>0 for u in units)

    with ThreadPoolExecutor(max_workers=2) as pool:
        def timed_decide(source, index, request_id, number):
            before = clock()
            decision, record = decide(source, index, request_id, number)
            after = clock()
            record['host_timing'] = {'decision_started_monotonic':before,
                'decision_finished_monotonic':after,'decision_seconds':after-before}
            return decision, record

        def launch(index):
            if (status is not None or not active(index) or started[index]>=max_decisions or
                    clock()>=deadline-reserve_seconds):
                return False
            source = state['players'][index]
            number = started[index]
            request_id = f'p{index+1}_q{number:04d}'
            started[index] += 1
            submitted = clock()
            future = pool.submit(timed_decide,source,index,request_id,number)
            pending[future] = {'index':index,'number':number,'request_id':request_id,
                               'source_loop':source['game_loop'],
                               'submitted_monotonic':submitted,
                               'observation_received_monotonic':state.get('host_received_monotonic')}
            future.add_done_callback(ready.put)
            return True

        for index in player_order:launch(index)
        while pending:
            try:
                future = ready.get(timeout=poll_seconds)
            except queue.Empty:
                if status is None:
                    if clock()>=deadline-5:
                        status = 'wall_time_limit'
                    else:
                        state = exchange({'op':'observe'})
                        if state.get('terminal'):status=terminal_status(state)
                continue
            meta = pending.pop(future)
            index = meta['index']
            decision, record = future.result()
            consumed = clock()
            timing = record['host_timing']
            timing.update({'submitted_monotonic':meta['submitted_monotonic'],
                'executor_wait_seconds':timing['decision_started_monotonic']-meta['submitted_monotonic'],
                'consumed_monotonic':consumed,
                'ready_wait_seconds':consumed-timing['decision_finished_monotonic'],
                'observation_received_monotonic':meta['observation_received_monotonic']})
            completed[index] += 1
            record.update({'request_id':meta['request_id'],'decision_index':meta['number'],
                           'source_loop':meta['source_loop'],'decision':serialize_decision(decision),
                           'scheduling':'independent'})
            if record.get('policy')=='ollama':
                errors[index] = errors[index]+1 if record.get('error') else 0
            if status is None and errors[index]>=MAX_CONSECUTIVE_MODEL_ERRORS:
                status = 'model_error_limit'
            if status is None and clock()>=deadline-5:
                status = 'wall_time_limit'
            if status is not None:
                discarded[index] += 1
                record['dispatch_status'] = 'discarded_before_dispatch'
                record['discard_reason'] = status
            else:
                dispatch_started = clock()
                state = exchange({'op':'dispatch_one','phase':'policy',
                                  'player_id':index+1,'request_id':meta['request_id'],
                                  'source_loop':meta['source_loop'],
                                  'decision':serialize_decision(decision),
                                  'origin':'format_fallback' if record.get('error') else record['policy']})
                dispatch_finished = clock()
                timing.update({'dispatch_started_monotonic':dispatch_started,
                    'dispatch_finished_monotonic':dispatch_finished,
                    'worker_round_trip_seconds':dispatch_finished-dispatch_started})
                if meta['observation_received_monotonic'] is not None:
                    timing['observation_receipt_to_dispatch_seconds'] = dispatch_started-meta['observation_received_monotonic']
                detail = next((d for d in state.get('dispatch_results',[])
                               if d.get('request_id')==meta['request_id']),None)
                if detail is None:raise RuntimeError('Worker did not acknowledge this inference request')
                record['dispatch_result'] = detail
                record['dispatch_status'] = detail['status']
                if state.get('terminal'):status=terminal_status(state)
            on_result(index,decision,record,state)
            if status is None and active(index) and completed[index]>=max_decisions:
                status = 'decision_limit'
                budget_exhausted_player = index+1
            # Resubmit immediately for this player, even while its opponent's
            # previous inference is still running or awaiting consumption.
            launch(index)
        if status is None:
            status = 'decision_limit' if all(v>=max_decisions for v in started) else 'wall_time_limit'
    return state,status,{'requests_started_per_player':started,'responses_per_player':completed,
                         'responses_discarded_before_dispatch':discarded,
                         'consecutive_model_errors_at_stop':errors,
                         'budget_exhausted_player':budget_exhausted_player,
                         'max_in_flight_per_player':1,'poll_seconds':poll_seconds,
                         'initial_player_order':[i+1 for i in player_order]}


def main():
    global MODEL
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_arguments(parser)
    parser.add_argument('--model',default='gemma4:latest')
    parser.add_argument('--expected-model-digest',help='Reject a cached model whose SHA-256 digest differs')
    parser.add_argument('--launch-game',action='store_true')
    parser.add_argument('--scenario',choices=['duel','cooperative'],default='duel')
    parser.add_argument('--camera-mode',choices=['fixed','follow-combat'],default='fixed',
                        help='Cooperative camera: fixed or centered on currently visible combat units')
    parser.add_argument('--policy',choices=['scripted','ollama'],default='scripted')
    parser.add_argument('--p1-policy',choices=[*BASELINES,'ollama'])
    parser.add_argument('--p2-policy',choices=[*BASELINES,'ollama'])
    parser.add_argument('--p1-profile',choices=['balanced','aggressive','cautious'],default='balanced')
    parser.add_argument('--p2-profile',choices=['balanced','aggressive','cautious'],default='balanced')
    parser.add_argument('--interface',choices=['commands','menu','index'],default='commands')
    parser.add_argument('--realtime',action='store_true')
    parser.add_argument('--schedule',choices=['barrier','independent'],default='barrier',
                        help='Independent dispatch requires realtime mode')
    parser.add_argument('--ollama-parallel',type=int,choices=[1,2],default=1,
                        help='Local backend concurrency; default 1')
    parser.add_argument('--max-decisions',type=int,default=60,
                        help='Maximum policy requests per player; rounds in barrier mode')
    parser.add_argument('--game-seconds',type=float,default=25)
    parser.add_argument('--wall-seconds',type=float,default=240)
    parser.add_argument('--clock-check-seconds',type=float,default=0,
                        help='Optional realtime idle check; consumes episode time without issuing commands')
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--model-seed',type=int,default=1729)
    parser.add_argument('--gap',type=float,default=8)
    parser.add_argument('--swap-sides',action='store_true')
    parser.add_argument('--layout',choices=['line','stagger'],default='line')
    parser.add_argument('--health',choices=['full','mixed'],default='full')
    parser.add_argument('--request-order',choices=['12','21'],default='12')
    parser.add_argument('--step-mul',type=int,default=8)
    parser.add_argument('--baseline-delay-seconds',type=float,default=0,
                        help='Explicit artificial wall delay for non-VLM policies; not a measured model latency profile')
    parser.add_argument('--observation-mode',choices=['image-and-state','state-only'],default='image-and-state')
    parser.add_argument('--label',default='match')
    parser.add_argument('--startup-trace',action='store_true',
                        help='Trace native protocol during initialization only')
    args = parser.parse_args()
    MODEL = args.model
    try:
        runtime = Runtime(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.schedule=='independent' and not args.realtime:
        parser.error('--schedule independent requires --realtime')
    if not 0<=args.clock_check_seconds<=2 or (args.clock_check_seconds>0 and not args.realtime):
        parser.error('Clock check requires realtime mode and an interval of 0 to 2 seconds')
    if not 1<=args.max_decisions<=100 or not 0<args.wall_seconds<=600 or not 0<args.game_seconds<=60:
        parser.error('Limits: 1–100 requests per player, up to 600 wall seconds, up to 60 game seconds')
    if not 6<=args.gap<=24 or not 1<=args.step_mul<=64 or not 0<=args.baseline_delay_seconds<=10:
        parser.error('Limits: gap 6–24, step_mul 1–64, baseline delay 0–10 seconds')
    default_policy = 'focus_fire' if args.policy=='scripted' else 'ollama'
    policies = [args.p1_policy or default_policy,args.p2_policy or default_policy]
    uses_model = 'ollama' in policies
    if args.realtime and uses_model and policies.count('ollama')==1 and args.baseline_delay_seconds<=0:
        parser.error('A mixed real-time comparison needs an explicit positive baseline cadence via --baseline-delay-seconds')
    player_order = tuple(int(p)-1 for p in args.request_order)
    scheduling = ('Independent completion-driven policy dispatch' if args.schedule=='independent'
                  else 'Concurrent policy requests with shared action barrier')
    cooperative = args.scenario == 'cooperative'
    if args.camera_mode != 'fixed' and not cooperative:
        parser.error('--camera-mode follow-combat requires --scenario cooperative')
    if cooperative and args.gap > 8:
        parser.error('Cooperative setup requires gap 6–8 so all three enemy identities can be verified before policy control')
    worker_file = 'cooperative_worker.py' if cooperative else 'worker.py'
    profiles = [args.p1_profile,args.p2_profile]
    scenario_version = 'cooperative_squads_v1' if cooperative else 'marine_duel_v2'
    plan = {'scenario':('Two disjoint 2+1 Marine squads share native player 1 against Computer/Easy player 2 (three Marines)' if cooperative else '3 Marines versus 3 Marines on Flat64; two native participants'),
            'policy':args.policy,'policies':policies,'model':MODEL if uses_model else None,
            'realtime':args.realtime,'scheduling':scheduling,
            'ollama_parallel':args.ollama_parallel if uses_model else None,
            'action_names':list(ACTION_NAMES),'scenario_version':scenario_version,
            'behavior_profiles':profiles,'behavior_profile_status':'Prompt instructions, not verified personality traits',
            'prompt_version':prompt_version(cooperative, args.interface),
            'timing_version':'host_segments_v1' if args.schedule=='independent' else 'native_loops_v1',
            'request_limit_semantics':'Independent mode truncates at the first exhausted player budget',
            'request_order_semantics':'Thread submission order; actual HTTP/server order may differ',
            'information':('Shared native RGB/team vision, disjoint command ownership, own squad and visible enemies plus read-only allies. Enemy elimination requires confirmed deaths of all initially visible roster members.' if cooperative else 'Own and visible enemy unit state; VLM optionally also receives native RGB. Scripts use state only.'),
            'model_error_stop_rule':'Stop after 3 consecutive response/request errors for either player',
            'limits':vars(args),'paid_calls':False,'downloads':False,
            'runtime':runtime.describe()}
    if not args.launch_game:
        print(json.dumps({'status':'preview_only',**plan},indent=2)); return
    runtime.validate()
    game = runtime.game
    if uses_model:
        if not shutil.which('ollama'):raise RuntimeError('Ollama not installed')
        with socket.socket() as check:
            check.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            check.bind(('127.0.0.1',PORT))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    run_dir = RUNS/stamp
    run_dir.mkdir(parents=True)
    plan['source_sha256'] = snapshot_sources(ROOT, run_dir)
    plan['started_utc'] = datetime.now(timezone.utc).isoformat()
    plan['map_sha256'] = hashlib.sha256((game/'Maps/Melee/Flat64.SC2Map').read_bytes()).hexdigest()
    (run_dir/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    name = 'sc2-arena-'+stamp.lower().replace('.','-')
    resources={'container_name':name,'model_server_pid':None,'profile':runtime.profile,
               'docker_context':runtime.context or 'current','initial_vm_status':None}
    def save_resources():
        (run_dir/'resources.json').write_text(json.dumps(resources,indent=2)+'\n')
    save_resources()
    print(json.dumps({'stage':'run_created','output':str(run_dir)}),flush=True)
    env = runtime.environment
    game_process = server = None
    log_handles = []
    records,history = [],[[],[]]
    status = 'initializing'
    final = None
    created = time.monotonic()
    inbox = queue.Queue()
    model_info = None
    clock_check = None
    match_started = None
    match_finished = None
    scheduler_stats = None
    closed = None
    previous_sigterm=signal.getsignal(signal.SIGTERM)
    def stop_requested(signum,frame):
        raise InterruptedError('Termination requested; cleaning up owned resources')
    signal.signal(signal.SIGTERM,stop_requested)
    try:
        plan['container_image_id'] = runtime.start(run_dir)
        resources['initial_vm_status'] = runtime.initial_vm_status
        save_resources()
        (run_dir/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        if uses_model:
            handle = (run_dir/'ollama.log').open('w');log_handles.append(handle)
            server_env = {k:v for k,v in os.environ.items() if k in ('PATH','HOME','TMPDIR','LANG','USER','LOGNAME','OLLAMA_MODELS')}
            server_env.update({'OLLAMA_HOST':f'127.0.0.1:{PORT}','OLLAMA_NO_CLOUD':'1',
                               'OLLAMA_NUM_PARALLEL':str(args.ollama_parallel),'OLLAMA_MAX_LOADED_MODELS':'1',
                               'OLLAMA_MAX_QUEUE':'2','OLLAMA_CONTEXT_LENGTH':'8192'})
            server = subprocess.Popen(['nice','-n','10',shutil.which('ollama'),'serve'],
                                      env=server_env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
            resources['model_server_pid']=server.pid;save_resources()
            for _ in range(60):
                if server.poll() is not None:raise RuntimeError('Local model server exited')
                try:
                    models = local_request('/api/tags',timeout=1)['models'];break
                except Exception:time.sleep(.25)
            else:raise RuntimeError('Local model server did not start')
            model_info = next((m for m in models if m.get('name')==MODEL),None)
            if model_info is None:raise RuntimeError('Required cached model unavailable')
            verify_model_digest(model_info, args.expected_model_digest)
            info = local_request('/api/show',{'model':MODEL},timeout=10)
            if 'vision' not in info.get('capabilities',[]):raise RuntimeError('Model lacks declared vision support')
            (run_dir/'model.json').write_text(json.dumps({'model':model_info,'show':info},indent=2)+'\n')
            # Warm before the game starts; no game state is sent in this request.
            warm = local_request('/api/generate',{'model':MODEL,'prompt':'','stream':False,
                                 'keep_alive':'5m','options':{'num_ctx':8192}},timeout=60)
            (run_dir/'warmup.json').write_text(json.dumps(warm)+'\n')
            verify_model_format(run_dir)
        command = runtime.native_command(
            name, ROOT, RUNS, f'/runs/{stamp}/{worker_file}',
            ['--output',f'/runs/{stamp}','--game-seconds',str(args.game_seconds),
             '--seed',str(args.seed),'--gap',str(args.gap),'--step-mul',str(args.step_mul),
             '--layout',args.layout,'--health',args.health], interactive=True)
        if args.realtime:command.append('--realtime')
        if cooperative:command.extend(['--camera-mode',args.camera_mode])
        if args.swap_sides:command.append('--swap-sides')
        if args.startup_trace:command.append('--startup-trace')
        handle = (run_dir/'game.stderr.log').open('w');log_handles.append(handle)
        game_process = subprocess.Popen(command,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                        stderr=handle,text=True,bufsize=1)
        def read_output():
            with (run_dir/'game.stdout.log').open('w') as f:
                for line in game_process.stdout:
                    f.write(line);f.flush()
                    if line.startswith('ARENA_JSON '):
                        message = json.loads(line[len('ARENA_JSON '):])
                        message['host_received_monotonic'] = time.monotonic()
                        inbox.put(message)
            inbox.put({'type':'eof'})
        threading.Thread(target=read_output,daemon=True).start()
        def receive():
            return receive_worker_message(inbox,created+args.wall_seconds)
        def send(value):
            game_process.stdin.write(json.dumps(value)+'\n');game_process.stdin.flush()
        state = receive()
        if state['type']!='state':raise RuntimeError('Expected initial state')
        print(json.dumps({'stage':'two_players_ready','loops':[p['game_loop'] for p in state['players']],
                          'output':str(run_dir)}),flush=True)
        def exchange(payload):
            send(payload)
            updated = receive()
            if updated['type']!='state':raise RuntimeError('Expected game state after operation')
            return updated
        if args.clock_check_seconds>0:
            state,clock_check = check_realtime_clock(state,args.clock_check_seconds,exchange)
        status = 'running'
        match_started = time.monotonic()
        rngs = [random.Random(args.seed+i) for i in range(2)]
        attacked_once = [False,False]
        def decide(source,index,request_id,number):
            if not any(u['side']=='friendly' and u['health']>0 for u in source['units']):
                return None,{'policy':'inactive_squad','player_id':index+1,'request_id':request_id,
                             'source_loop':source['game_loop'],'selected_choice':'CONTINUE',
                             'wall_seconds':0,'error':None}
            if policies[index]=='ollama':
                return infer(source,list(history[index]),run_dir,index,args.interface,request_id,
                             args.model_seed,args.observation_mode,profiles[index],realtime=args.realtime)
            start = time.monotonic()
            choice = baseline_choice(policies[index],source,rngs[index],attacked_once[index])
            if args.baseline_delay_seconds:time.sleep(args.baseline_delay_seconds)
            return command_menu(source)[choice]['decision'],{'policy':policies[index],'player_id':index+1,
                                     'request_id':request_id,'source_loop':source['game_loop'],
                                     'selected_choice':choice,'artificial_delay_seconds':args.baseline_delay_seconds,
                                     'wall_seconds':time.monotonic()-start,'error':None}
        def save_result(index,decision,record,updated):
            records.append(record)
            with (run_dir/'decisions.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            detail = record.get('dispatch_result',{})
            if policies[index]=='attack_once' and record.get('selected_choice','').startswith('ATTACK_') and detail.get('status') in ('accepted','accepted_pruned'):
                attacked_once[index]=True
            if detail.get('submitted_commands',0)>0:
                # Retain the applied command/fallback, not an unexecuted suggestion.
                if detail.get('status')=='accepted' and record.get('selected_choice'):
                    history[index].append({'choice':record['selected_choice']})
                else:
                    history[index].append({'dispatch_status':detail.get('status'),
                                           'decision':detail.get('applied',serialize_decision(decision))})
            elif detail.get('status')=='continued_without_command':
                history[index].append({'choice':'CONTINUE'})
            print(json.dumps({'player_id':index+1,'request_id':record.get('request_id'),
                              'source_loop':record['source_loop'],
                              'dispatch_status':record.get('dispatch_status'),
                              'loops':[p['game_loop'] for p in updated['players']],
                              'terminal':updated.get('terminal')}),flush=True)
        if args.schedule=='independent':
            state,status,scheduler_stats = run_independent(
                state,decide=decide,exchange=exchange,on_result=save_result,
                max_decisions=args.max_decisions,deadline=created+args.wall_seconds,
                reserve_seconds=65 if uses_model else 15,player_order=player_order)
        else:
            consecutive_errors = [0,0]
            with ThreadPoolExecutor(max_workers=2) as pool:
                for round_index in range(args.max_decisions):
                    if state.get('terminal'):
                        status=terminal_status(state);break
                    reserve_seconds = 65 if uses_model else 15
                    if time.monotonic()-created>=args.wall_seconds-reserve_seconds:
                        status='wall_time_limit';break
                    source_loops = [p['game_loop'] for p in state['players']]
                    request_ids = [f'p{i+1}_q{round_index:04d}' for i in range(2)]
                    jobs = {i:pool.submit(decide,state['players'][i],i,request_ids[i],round_index)
                            for i in player_order}
                    pair = [jobs[i].result(timeout=65) for i in range(2)]
                    decisions = [serialize_decision(decision) for decision,_ in pair]
                    for i,(_,record) in enumerate(pair):
                        if policies[i]=='ollama':
                            consecutive_errors[i] = consecutive_errors[i]+1 if record.get('error') else 0
                    if any(v>=MAX_CONSECUTIVE_MODEL_ERRORS for v in consecutive_errors):
                        status='model_error_limit'
                        for i,(decision,record) in enumerate(pair):
                            record.update({'round':round_index,'request_id':request_ids[i],
                                           'decision':decisions[i],'scheduling':'barrier',
                                           'dispatch_status':'discarded_before_dispatch',
                                           'discard_reason':status})
                            save_result(i,decision,record,state)
                        break
                    state = exchange({'op':'step','phase':'policy','decisions':decisions,
                                      'source_loops':source_loops,'request_ids':request_ids,
                                      'origins':['format_fallback' if record.get('error') else record['policy']
                                                 for _,record in pair]})
                    for i,(decision,record) in enumerate(pair):
                        detail = next((d for d in state.get('dispatch_results',[]) if d['player_id']==i+1),{})
                        record.update({'round':round_index,'request_id':request_ids[i],
                                       'decision':decisions[i],'scheduling':'barrier',
                                       'dispatch_result':detail,'dispatch_status':detail.get('status','unknown')})
                        save_result(i,decision,record,state)
                else:status='decision_limit'
            scheduler_stats = {'consecutive_model_errors_at_stop':consecutive_errors}
        if state.get('terminal'):status=terminal_status(state)
        final = state
        match_finished = time.monotonic()
        send({'op':'close'})
        closed = receive()
        if closed['type']!='closed':raise RuntimeError('Expected worker shutdown')
        game_process.wait(timeout=20)
        if game_process.returncode:raise RuntimeError('Game worker failed')
    except Exception as exc:
        status = f'error: {type(exc).__name__}: {exc}'
    finally:
        # A repeated supervisor SIGTERM must not interrupt resource cleanup.
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        cleanup_errors = []
        if game_process is not None and game_process.poll() is None:
            try:
                subprocess.run(runtime.docker+['stop','--time','10',name],
                               env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=20)
                try:game_process.wait(timeout=15)
                except subprocess.TimeoutExpired:game_process.kill();game_process.wait(timeout=5)
            except Exception as exc:cleanup_errors.append({'resource':'game_container','error':str(exc)})
        if game_process is not None:
            # The daemon may outlive a crashed Docker CLI. Remove this launch's
            # unique container even when that CLI has already exited.
            try:remove_owned_container(name,env,context=runtime.context)
            except Exception as exc:cleanup_errors.append({'resource':'owned_container_removal','error':str(exc)})
        if server is not None and server.poll() is None:
            try:local_request('/api/generate',{'model':MODEL,'keep_alive':0},timeout=5)
            except Exception:pass
            try:
                os.killpg(server.pid,signal.SIGTERM)
                try:server.wait(timeout=8)
                except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait(timeout=5)
            except Exception as exc:cleanup_errors.append({'resource':'model_server','error':str(exc)})
        cleanup_errors.extend(runtime.close(run_dir))
        for handle in log_handles:handle.close()
        summary = {'status':status,'policy':args.policy,'interface':args.interface,'realtime':args.realtime,
                   'policies':policies,'scenario_version':scenario_version,'behavior_profiles':profiles,
                   'scheduling':scheduling,'schedule':args.schedule,
                   'ollama_parallel':args.ollama_parallel if uses_model else None,
                   'scheduler_stats':scheduler_stats,
                   'decision_calls':len(records),'decisions_per_player':[sum(r['player_id']==i+1 for r in records) for i in range(2)],
                   'model_response_errors':sum(r.get('error') is not None for r in records),
                   'responses_discarded_before_dispatch':[sum(r['player_id']==i+1 and
                        r.get('dispatch_status')=='discarded_before_dispatch' for r in records) for i in range(2)],
                   'responses_discarded_before_dispatch_after_terminal':[sum(r['player_id']==i+1 and
                        r.get('dispatch_status')=='discarded_before_dispatch' and
                        r.get('discard_reason') in ('duel_completed','cooperative_completed','game_time_limit','engine_ended') for r in records) for i in range(2)],
                   'worker_result':closed,
                   'clock_check':clock_check,'final_state':final,
                   'policy_phase_wall_seconds':(match_finished-match_started) if match_finished is not None else None,
                   'total_wall_seconds':time.monotonic()-created,'vm_started_by_runner':runtime.vm_started,
                   'vm_stopped_by_runner':runtime.vm_stopped,'server_stopped':server is None or server.poll() is not None,
                   'cleanup_errors':cleanup_errors,
                   'game_process_stopped':game_process is None or game_process.poll() is not None,
                   'model_digest':model_info.get('digest') if model_info else None,
                   'outcome_scope':'Tactical roster elimination; native bases remain outside the result.'}
        (run_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        resources['cleanup_completed']=not cleanup_errors
        save_resources()
        print(json.dumps({'status':status,'calls':len(records),'output':str(run_dir)}),flush=True)
        signal.signal(signal.SIGTERM,previous_sigterm)
    if status.startswith('error:') or status=='model_error_limit' or cleanup_errors:raise SystemExit(1)


if __name__=='__main__':main()
