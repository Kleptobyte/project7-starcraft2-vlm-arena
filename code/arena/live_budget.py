"""Bounded running-clock comparison, separate from the archived stepped study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
from itertools import permutations
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import threading
import time

from . import budget_checks as checks
from . import run_match as model
from .policies import baseline_choice, command_menu, serialize_decision
from .query_schedule import QuerySchedule
from .run_budget import ROOT, QUESTION, append, save, start_model, terminate_group, utc
from .runtime import Runtime, add_runtime_arguments, remove_owned_container, snapshot_sources

STUDIES = ROOT.parent / 'studies'
ARMS = ('dense', 'event', 'script')
PERIOD = 16
POLL = .14
SOURCE_PLAN = STUDIES / 'inference/plan.json'
PROTOCOL = STUDIES / 'realtime/protocol.md'


def plan():
    old = json.loads(SOURCE_PLAN.read_text())
    contexts = old['evaluation']['contexts']
    selected = [c for c in contexts if c['seed_slot'] == min(x['seed_slot'] for x in contexts if x['geometry_index'] == c['geometry_index'])]
    if len(selected) != 12 or len({c['geometry_index'] for c in selected}) != 12:
        raise ValueError('Expected 12 distinct geometries')
    orders = list(permutations(ARMS))
    result = {'question': QUESTION, 'model': old['model'], 'clock': 'realtime', 'game_seconds': 25,
              'request_timeout_seconds': 60, 'game_wall_seconds': 150, 'campaign_wall_seconds': 3600,
              'period_loops': PERIOD, 'poll_seconds': POLL, 'max_initial_displacement': 1.,
              'source_plan_sha256': hashlib.sha256(SOURCE_PLAN.read_bytes()).hexdigest(),
              'protocol_sha256': hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
              'qualification': [dict(old['pilot']['contexts'][0], arm_order=list(ARMS), controller_order=0)],
              'evaluation': [dict(c, arm_order=list(orders[i % 6]), controller_order=i % 2) for i,c in enumerate(selected)]}
    return result


def verify_initial(run, context, state):
    rows = [json.loads(s) for s in (run/'environment.jsonl').read_text().splitlines()]
    v = checks.check_initial_state(rows, frame_dir=run)
    save(run/'initial.json', v)
    if not v['ok']:
        raise ValueError(str(v['errors']))
    setup = next(r for r in rows if r['type'] == 'setup')
    if not setup['realtime'] or setup['seed'] != context['seed'] or setup['start_loop'] != state['players'][0]['game_loop']:
        raise ValueError('Wrong game clock or seed')
    for units, expected in zip(setup['initial_owned_units'], (context['expected_friendly_hp_by_spawn'], context['expected_enemy_hp_by_spawn'])):
        if [u['health'] for u in sorted(units, key=lambda x:x['spawn_slot'])] != expected:
            raise ValueError('Initial health differs from the registered assignment')
    return v


def max_displacement(a, b):
    def keyed(v):
        return {(group, u['health']): (u['x'],u['y']) for group, units in
                [*[(s['logical_controller_id'],s['units']) for s in v['squads']], ('enemy', v['enemies']['units'])] for u in units}
    x, y = keyed(a), keyed(b)
    if x.keys() != y.keys() or len(x) != 6:
        raise ValueError('Unmatched initial health, ownership, or roster')
    return max(math.dist(x[k], y[k]) for k in x)


@contextmanager
def worker(runtime, output, run, context, deadline):
    name = f'sc2-arena-live-{os.getpid()}-{time.monotonic_ns()}'
    args = ['--output', '/runs/'+str(run.relative_to(output)), '--launch-game', '--seed', str(context['seed']),
            '--gap', str(context['gap']), '--layout', context['layout'], '--game-seconds', '25']
    if context['swap_sides']:
        args.append('--swap-sides')
    cmd = runtime.native_command(name,output/'source',output,'/arena/live_worker.py',args,interactive=True)
    save(run/'launch.json', {'command':cmd,'container':name,'created_utc':utc()})
    inbox = queue.Queue()
    log = (run/'worker.log').open('w')
    process = reader = None
    closed = None
    cleanup = []

    def receive():
        try:
            for line in process.stdout:
                log.write(line)
                if line.startswith('ARENA_JSON '):
                    inbox.put(json.loads(line[11:]))
        finally:
            inbox.put({'type':'error','error':'Worker pipe closed'})

    def exchange(msg, limit=None):
        t = time.monotonic()
        if t >= (limit if limit is not None else deadline):
            raise TimeoutError('Game wall-time limit')
        process.stdin.write(json.dumps(msg)+'\n'); process.stdin.flush()
        res = model.receive_worker_message(inbox, deadline if limit is None else limit)
        done = time.monotonic()
        append(run/'rpc.jsonl',{'op':msg['op'],'request_id':msg.get('request_id'),'sent':t,'received':done,
                               'loop':res['players'][0]['game_loop'] if res['type']=='state' else None})
        return res
    try:
        process = subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                   text=True,bufsize=1,env=runtime.environment,start_new_session=True)
        reader = threading.Thread(target=receive,daemon=True); reader.start()
        state = model.receive_worker_message(inbox,deadline)
        if state['type'] != 'state':
            raise RuntimeError('Missing initial native observation')
        yield state,exchange
    finally:
        if process is not None:
            if process.poll() is None:
                try:
                    closed = exchange({'op':'close'},time.monotonic()+35)
                    if closed.get('type')!='closed' or closed.get('replay_error') or not closed.get('replay'):
                        cleanup.append('Missing clean close/replay: '+str(closed.get('replay_error')))
                except Exception as exc:
                    cleanup.append('close: '+str(exc))
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                pass
            for label, action in [('container', lambda:remove_owned_container(name,runtime.environment,runtime.context)),
                                  ('process', lambda:terminate_group(process))]:
                try: action()
                except Exception as exc: cleanup.append(label+': '+str(exc))
            if reader:
                reader.join(timeout=5)
                if reader.is_alive(): cleanup.append('Worker reader still alive')
        log.close()
        save(run/'cleanup.json', {'errors':cleanup,'native_close':closed is not None and closed.get('type')=='closed',
                                  'process_returncode':process.returncode if process is not None else None})
        if cleanup:
            raise RuntimeError('Worker cleanup: '+str(cleanup))


def current_loop(state):
    loops=[p['game_loop'] for p in state['players']]
    if len(loops)!=2 or loops[0]!=loops[1]: raise ValueError('Squad clocks disagree')
    return loops[0]


def play(state, exchange, run, arm, context, model_seed, deadline):
    start = current_loop(state)
    last_loop=start
    schedules = [QuerySchedule(arm) for _ in range(2)] if arm!='script' else None
    pending, previous = {}, [None,None]
    last_tick, counts = [-1,-1], [0,0]
    order = (0,1) if context['controller_order']==0 else (1,0)
    ready = queue.Queue()
    records = []
    next_poll = time.monotonic()+POLL

    def decide(p, i, ident):
        if arm!='script':
            return model.infer(p,[],run,i,interface='index',request_id=ident,model_seed=model_seed,
                               observation_mode='image-and-state',profile='none',realtime=True)
        choice = baseline_choice('focus_fire',p)
        return command_menu(p)[choice]['decision'], {'selected_choice':choice}

    def finish(f):
        nonlocal state
        i,p,tick,ident,issued = pending.pop(f)
        intent, raw = f.result()
        if schedules:
            schedules[i].record_query(p,tick,raw.get('selected_choice'), intent)
        r={'id':ident,'player':i+1,'source_loop':p['game_loop'],'source_tick':tick,
           'choice':raw.get('selected_choice'),'intent':serialize_decision(intent),'issued':issued,
           'error':raw.get('error'),'http_start':raw.get('request_started_monotonic'),
           'http_end':raw.get('response_finished_monotonic'),'http_seconds':raw.get('wall_seconds'),
           'prompt_tokens':raw.get('response',{}).get('prompt_eval_count'),
           'output_tokens':raw.get('response',{}).get('eval_count'),
           'server_ns':raw.get('response',{}).get('total_duration')}
        if state.get('terminal'):
            r.update(status='discarded_after_terminal',terminal_loop=current_loop(state),dispatch=None)
        else:
            state = exchange({'op':'dispatch_one','phase':'policy','player_id':i+1,'request_id':ident,
                              'source_loop':p['game_loop'],'decision':serialize_decision(intent),
                              'origin':('focus_fire' if not schedules else 'format_fallback' if raw.get('error') else 'ollama')})
            d=state['dispatch_results'][0]
            if d['request_id']!=ident or d['player_id']!=i+1: raise ValueError('Mismatched dispatch response')
            previous[i]=d
            r.update(status=d['status'],dispatch=d,terminal_loop=current_loop(state) if state.get('terminal') else None)
        append(run/'responses.jsonl',r); records.append(r)

    with ThreadPoolExecutor(max_workers=2) as pool:
        while True:
            if time.monotonic()>=deadline: raise TimeoutError('Game wall-time limit')
            while not ready.empty(): finish(ready.get_nowait())
            loop=current_loop(state)
            if loop < last_loop: raise ValueError('Native clock went backwards')
            last_loop=loop
            if state.get('terminal'):
                if not pending: break
                finish(ready.get(timeout=max(.01,deadline-time.monotonic())))
                continue
            tick=(loop-start)//PERIOD
            if tick >= 35: raise ValueError('Game continued past the registered horizon')
            busy={meta[0] for meta in pending.values()}
            for i in order:
                if i in busy or tick<=last_tick[i]: continue
                last_tick[i]=tick
                p=state['players'][i]
                active=any(u['side']=='friendly' and u['health']>0 for u in p['units'])
                trigger = schedules[i].evaluate(p,tick,previous[i]) if schedules else {'query':active,'reasons':['script_check']}
                append(run/'checks.jsonl',{'player':i+1,'loop':loop,'tick':tick,'trigger':trigger})
                if not trigger['query']: continue
                if counts[i]>=(18 if arm=='event' else 35): raise ValueError('Exceeded per-squad request limit')
                counts[i]+=1
                ident=f'p{i+1}_q{counts[i]:03d}'
                issued=time.monotonic()
                append(run/'issued.jsonl',{'id':ident,'model':bool(schedules),'issued':issued,'player':i+1,
                                          'source_loop':p['game_loop'],'source_tick':tick,'frame':p['frame'],'frame_sha256':p['frame_sha256']})
                f=pool.submit(decide,p,i,ident)
                pending[f]=(i,p,tick,ident,issued)
                f.add_done_callback(ready.put)
            if time.monotonic()>=next_poll:
                state=exchange({'op':'observe'}); next_poll=time.monotonic()+POLL
            else:
                try: f=ready.get(timeout=max(.001,next_poll-time.monotonic()))
                except queue.Empty: continue
                finish(f)
    t=state['terminal']
    if t['kind'] not in ('game_time_limit','cooperative_elimination'):
        raise RuntimeError('Unexpected terminal: '+str(t))
    if sum(counts)!=len(records): raise RuntimeError('Missing completed responses')
    won=t['kind']=='cooperative_elimination' and t['winner']=='agents'
    return {'terminal':t,'won':won,'deaths':[n-k for n,k in zip((2,1),t['alive_by_agent'])],
            'game_loops':current_loop(state)-start,'start_loop':start,'terminal_loop':current_loop(state),
            'requests':len(records) if schedules else 0,'policy_choices':len(records),
            'model_errors':sum(bool(r['error']) for r in records),
            'missing_token_rows':sum(r['prompt_tokens'] is None or r['output_tokens'] is None for r in records) if schedules else 0}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def inside_request(run):
    samples=[r for r in rows(run/'rpc.jsonl') if r['op']=='observe']
    return sum(any(r['http_start'] <= obs['sent'] <= obs['received'] <= r['http_end'] and
                   obs['loop']>r['source_loop'] for obs in samples) for r in rows(run/'responses.jsonl') if r['http_start'] is not None)


def clock_evidence(path):
    s=json.loads(path.read_text()); c=s['clock_check']
    if not s['realtime'] or not s['game_process_stopped'] or s['cleanup_errors'] or not all(b>a for a,b in zip(c['before_loops'],c['after_loops'])):
        raise RuntimeError('Independent no-step native clock check did not qualify')
    return {'source':str(path.resolve()),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'check':c}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--panel',choices=('initial','confirmation'),default='initial')
    p.add_argument('--clock-proof',type=Path)
    p.add_argument('--expected-image-id')
    p.add_argument('--ollama-binary',default='ollama')
    p.add_argument('--launch-game',action='store_true')
    add_runtime_arguments(p)
    a=p.parse_args(); confirm=a.panel=='confirmation'
    folder=STUDIES/'realtime/confirmation';cfg=json.loads((folder/'plan.json').read_text()) if confirm else plan()
    if not a.launch_game:
        print(json.dumps({'qualification_games':sum(len(c['arm_order']) for c in cfg['qualification']),
                          'evaluation_games':sum(len(c['arm_order']) for c in cfg['evaluation']),'launch':False})); return 0
    if not a.clock_proof or not a.expected_image_id: p.error('Native runs require a clock proof and a pinned image ID')
    clockproof=clock_evidence(a.clock_proof)
    runtime=Runtime(a); runtime.validate()
    output=a.output.expanduser().resolve(); output.mkdir(parents=True,exist_ok=False)
    (output/'source').mkdir()
    hashes=snapshot_sources(ROOT,output/'source'); save(output/'plan.json',cfg)
    shutil.copy2((folder/'protocol.md') if confirm else PROTOCOL,output/'protocol.md')
    reused=None; extra={}
    if confirm:
        from .live_qualification import inherited, digest
        reused=inherited(STUDIES,ROOT,runtime.game,a.expected_image_id,clockproof,output)
        save(output/'qualification.json',dict(reused,utc=utc()))
        extra={'lock_sha256':digest(output/'lock.json')}
    save(output/'manifest.json',{'created_utc':utc(),'source_sha256':hashes,'runtime':runtime.describe(),
                                 'model_binary':str(a.ollama_binary),'expected_image_id':a.expected_image_id,
                                 'clock_proof':clockproof,**extra,'plan_sha256':hashlib.sha256((output/'plan.json').read_bytes()).hexdigest()})
    started=time.monotonic(); deadline=started+cfg['campaign_wall_seconds']
    completed=[]; cleanup=[]; failure=None; server=server_log=None; qual=bool(reused)

    def interrupt(signum, frame): raise InterruptedError(f'Signal {signum}')
    previous=signal.signal(signal.SIGTERM,interrupt)
    try:
        def resources():
            snap=checks.resource_snapshot(output,owned_pids=() if server is None else (server.pid,))
            append(output/'resources.jsonl',snap)
            guard=checks.resource_guard(snap,min_disk_free_gib=8)
            if not guard['ok']: raise RuntimeError(str(guard['errors']))
        resources()
        server,server_log=start_model(output,cfg,a.ollama_binary)
        image=runtime.start(output)
        save(output/'runtime.json',{'image_id':image,'initial_vm_status':runtime.initial_vm_status,'vm_started':runtime.vm_started})
        if image!=a.expected_image_id: raise RuntimeError('Native image differs from the registered image')
        for phase in (('evaluation',) if confirm else ('qualification','evaluation')):
            if phase=='evaluation' and not qual: raise RuntimeError('Unqualified live setup')
            for ctx in cfg[phase]:
                block=[]
                for arm in ctx['arm_order']:
                    if time.monotonic()+cfg['game_wall_seconds']>deadline: raise TimeoutError('Campaign limit')
                    resources(); run=output/phase/ctx['context_id']/arm; run.mkdir(parents=True,exist_ok=False)
                    astart=time.monotonic(); gd=min(deadline,astart+cfg['game_wall_seconds'])
                    label={'phase':phase,'context':ctx['context_id'],'arm':arm}
                    append(output/'attempts.jsonl',dict(label,started=utc()))
                    with worker(runtime,output,run,ctx,gd) as (state,exchange):
                        initial=verify_initial(run,ctx,state)
                        displacements=[max_displacement(o['canonical'],initial['canonical']) for o in block]
                        spread=max(displacements,default=0.)
                        if spread>cfg['max_initial_displacement']:
                            raise RuntimeError(f'Unmatched initial positions: {spread:.4f} map units')
                        result=play(state,exchange,run,arm,ctx,cfg['model']['seed'],gd)
                    env=json.loads((run/'environment_summary.json').read_text())
                    if env['cooperative_outcome']!=result['terminal'] or env['enemy_action_commands_sent']!=0:
                        raise RuntimeError('Native close disagrees with the final observation')
                    if confirm and arm!='script' and (result['model_errors'] or result['missing_token_rows'] or not inside_request(run)):
                        raise RuntimeError('Model, clock or token telemetry failed; keep attempted game')
                    detail=[r.get('dispatch') or {} for r in rows(run/'responses.jsonl')]
                    r=dict(label,**result,wall_seconds=time.monotonic()-astart,fingerprint=initial['fingerprint'],
                           max_displacement_from_previous_arms=spread,observed_in_flight=inside_request(run),
                           accepted_intent=sum(bool(d.get('native_fully_accepted')) and not d.get('validation_error') and
                                               d.get('origin') in ('ollama','focus_fire') for d in detail))
                    save(run/'result.json',r); completed.append(r); block.append(initial); append(output/'completed.jsonl',r)
                    print(json.dumps({k:r[k] for k in ('phase','context','arm','won','deaths','requests','observed_in_flight','accepted_intent','max_displacement_from_previous_arms')}),flush=True)
            if phase=='qualification':
                q=[r for r in completed if r['phase']==phase and r['arm']!='script']
                gates={'three_games':len(completed)==3,'observed_clock_inside_both_methods':all(r['observed_in_flight']>0 for r in q),
                       'responses_and_tokens':all(r['requests']>0 and r['model_errors']==r['missing_token_rows']==0 for r in q),
                       'native_accepted_model_intent':sum(r['accepted_intent'] for r in q)>0,
                       'native_accepted_script_intent':any(r['arm']=='script' and r['accepted_intent']>0 for r in completed)}
                qual=all(gates.values()); save(output/'qualification.json',{'passed':qual,'gates':gates,'utc':utc()})
                if not qual: raise RuntimeError('Failed qualification: '+str(gates))
    except (Exception, KeyboardInterrupt) as exc:
        failure=f'{type(exc).__name__}: {exc}'
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        try: terminate_group(server)
        except Exception as exc: cleanup.append({'model_server':str(exc)})
        if server_log: server_log.close()
        cleanup.extend(runtime.close(output)); signal.signal(signal.SIGTERM,previous)
        summary={'status':'complete' if not failure and not cleanup else 'stopped','qualification_passed':qual,
                 'finished_utc':utc(),'attempted':len(rows(output/'attempts.jsonl')),'completed':len(completed),
                 'failure':failure,'cleanup_errors':cleanup,'vm_stopped_by_runner':runtime.vm_stopped,
                 'owned_server_stopped':server is None or server.poll() is not None,'wall_seconds':time.monotonic()-started}
        save(output/'campaign.json',summary); print(json.dumps(summary),flush=True)
    return int(bool(failure or cleanup))


if __name__=='__main__':
    raise SystemExit(main())
