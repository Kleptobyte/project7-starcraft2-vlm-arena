"""Recount running-clock games from saved requests, dispatch records, frames and native events. No game or model calls."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


def read(p): return json.loads(p.read_text())
def rows(p): return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def check(value, message):
    if not value: raise ValueError(message)


def native_span_during_request(polls, start, end):
    # Both complete observations must be strictly inside the timed host request.
    loops=[p['loop'] for p in polls if start<p['sent']<=p['received']<end]
    return max(loops)-min(loops) if len(loops)>=2 else None


def signature(c):
    pt=c.get('target_world_space_pos')
    return (int(c['ability_id']),tuple(sorted(map(int,c.get('unit_tags',[])))),
            int(c.get('target_unit_tag',0)), (pt.get('x',0),pt.get('y',0)) if pt is not None else None,
            c.get('queue_command',False))


def echoes(events):
    """Require a complete one-to-one chronological match within a native-command signature.

    Duplicate sightings of the same execution loop and payload are one event. Ambiguous
    or incomplete signature groups are left unmatched; no inference from acceptance alone.
    """
    submits=defaultdict(list); seen=defaultdict(dict)
    for idx,e in enumerate(events):
        if e['type']=='dispatch' and e['phase']=='policy':
            for d in e['players']:
                check(len(d.get('native_commands',[])) == len(d['engine_action_results']) == d['submitted_commands'], 'Missing native payload or acknowledgement')
                for n,(cmd,code) in enumerate(zip(d.get('native_commands',[]),d['engine_action_results'])):
                    if code==1:
                        submits[signature(cmd)].append((idx,d['request_id'],n,d['source_loop'],d['validation_loop']))
        if e['type']=='native_events':
            for p in e['players']:
                for action in p['observed_actions']:
                    cmd=action.get('action_raw',{}).get('unit_command'); loop=action.get('game_loop')
                    if cmd and loop is not None: seen[signature(cmd)].setdefault(loop,idx)
    found=defaultdict(list)
    for sig,ss in submits.items():
        times=sorted(seen[sig].items())
        if len(ss)!=len(times): continue
        valid=all(observed_index>di and t>=vl and (i+1==len(ss) or t<ss[i+1][4])
                  for i,((di,rid,n,src,vl),(t,observed_index)) in enumerate(zip(ss,times)))
        if valid:
            for (_,rid,n,src,vl),(t,_) in zip(ss,times): found[rid].append({'command':n,'executed_loop':t,'age':t-src})
    return found


def per_game(g, context=None):
    rr=read(g/'result.json'); ismodel=rr['arm']!='script'
    events=rows(g/'environment.jsonl'); calls=rows(g/'issued.jsonl'); answers=rows(g/'responses.jsonl'); rpcs=rows(g/'rpc.jsonl')
    states=[e for e in events if e['type']=='state']; setup=next(e for e in events if e['type']=='setup'); end=states[-1]['terminal']
    native=read(g/'environment_summary.json'); cleanup=read(g/'cleanup.json'); init=read(g/'initial.json')
    check(setup['realtime'] and native['realtime'] and not cleanup['errors'] and cleanup['native_close'],'Invalid game lifecycle')
    computed=hashlib.sha256(json.dumps(init['canonical'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    check(init['ok'] and computed==init['fingerprint']==rr['fingerprint'],'Invalid initial state')
    if context is not None:
        check(setup['seed']==context['seed'] and rr['context']==context['context_id'] and rr['arm']==g.name,'Misassigned game')
        for side,values in zip(setup['initial_owned_units'],(context['expected_friendly_hp_by_spawn'],context['expected_enemy_hp_by_spawn'])):
            check([u['health'] for u in sorted(side,key=lambda u:u['spawn_slot'])]==values,'Initial health differs from plan')
    fixture=read(g/'map.json');check(setup['fixture_sha256']==fixture['derived_sha256'] and sha(g/'fixture.galaxy')==fixture['addition_sha256'],'Fixture source changed')
    check(64<=setup['start_loop']<=68 and end==rr['terminal']==native['cooperative_outcome'], 'Bad terminal or late initial frame')
    check(end['kind'] in ('cooperative_elimination','game_time_limit') and not (end['termination'] and end['truncation']), 'Bad end classification')
    check(native['enemy_action_commands_sent']==0,'Enemy received a policy command')
    check(sha(g/native['replay']['file'])==native['replay']['sha256'],'Replay digest changed')
    living=[sum(u['side']=='friendly' and u['health']>0 for u in p['units']) for p in states[-1]['players']]
    dead={tag for e in events if e['type']=='native_events' for p in e['players'] for tag in p['dead_tags']}
    own=[len(set(group)&dead) for group in setup['rosters']]; kills=len(set(setup['enemy_roster'])&dead)
    check(own==[2-living[0],1-living[1]]==rr['deaths'] and kills==end['enemy_confirmed_dead'],'Unreconciled native deaths')
    loops=states[-1]['players'][0]['game_loop']-setup['start_loop']; check(loops==rr['game_loops'],'Elapsed native loops disagree')
    check(len(calls)==len(answers)==len({x['id'] for x in calls})==len({x['id'] for x in answers}) and
          {x['id'] for x in calls}=={x['id'] for x in answers},'Unreconciled issued requests')
    native_dispatch={d['request_id']:d for e in events if e['type'] in ('dispatch','discarded_after_terminal') for d in e['players']}
    sourceobs={(s['players'][i]['game_loop'],i+1,s['players'][i]['frame']):s['players'][i] for s in states for i in (0,1)}
    model_files={}
    for f in (g/'model_requests').glob('*.json'):
        r=read(f); check(r['request_id'] not in model_files,'Repeated model output ID');model_files[r['request_id']]=r
    check(set(model_files)==({c['id'] for c in calls} if ismodel else set()),'Missing or extra model response')
    execs=echoes(events); byid={c['id']:c for c in calls}; array=[]
    checks=rows(g/'checks.jsonl'); rules={(x['player'],x['tick']):x['trigger'] for x in checks if x['trigger']['query']}
    free_active=sum(bool(x['trigger'].get('owned_units')) for x in checks) if ismodel else None
    check(len(rules)==len(calls),'Eligible and issued decisions disagree')
    friendly=[set(roster) for roster in setup['rosters']]
    polls=[r for r in rpcs if r['op']=='observe']; windows=0
    for ans in answers:
        rid=ans['id']; c=byid[rid]; player=c['player']; src=c['source_loop']; d=ans['dispatch'] or {}; status=ans['status']
        check(src==ans['source_loop'] and ans['player']==player and c['model']==ismodel, 'Response source mismatch')
        check(c['frame_sha256']==sha(g/c['frame'])==sourceobs[src,player,c['frame']]['frame_sha256'],'Source image digest mismatch')
        if d:
            check(native_dispatch[rid]==d and all(set(tags)<=friendly[player-1] for tags in d.get('owned_command_tags',[])), 'Dispatch or ownership mismatch')
        else: check(rid not in native_dispatch and status=='discarded_after_terminal','Unattributed dispatch')
        record=model_files.get(rid,{}); inside_span=None
        if ismodel:
            check(record['realtime'] and record['input_frame_sha256']==c['frame_sha256'] and
                  (record.get('selected_choice')==ans['choice'] and record.get('error')==ans['error']), 'Model record disagrees')
            check(record['observation_mode']=='image-and-state' and record['interface']=='index' and record['behavior_profile']=='none','Wrong policy inputs')
            check(record['response_finished_monotonic']==ans['http_end'] and record['request_started_monotonic']==ans['http_start'] and
                  record.get('response',{}).get('prompt_eval_count')==ans['prompt_tokens'] and record.get('response',{}).get('eval_count')==ans['output_tokens'],'Missing or mismatched telemetry')
            windows+=int(any(ans['http_start']<=p['sent']<=p['received']<=ans['http_end'] and p['loop']>src for p in polls))
            inside_span=native_span_during_request(polls,ans['http_start'],ans['http_end'])
        vl=d.get('validation_loop'); age=vl-src if vl is not None else None
        check(age is None or age>=0 and age==d['observation_age_at_validation_loops'],'Invalid observation age')
        targeted=bool(ans['intent']); stale=bool(d.get('unavailable_targets') or d.get('unavailable_actors'))
        array.append({'id':rid,'player':player,'source_loop':src,'source_tick':c['source_tick'],'choice':ans['choice'],
                      'http_s':ans['http_seconds'],'native_loops_strictly_inside_request':inside_span,'prompt':ans['prompt_tokens'],'out':ans['output_tokens'],
                      'trigger_reasons':rules[player,c['source_tick']]['reasons'],
                      'ticks_since_previous_query':rules[player,c['source_tick']].get('ticks_since_query'),
                      'age_at_validation':age,'native_execution':execs.get(rid,[]),'status':status,'command_intent':targeted,
                      'late':status=='discarded_after_terminal','stale':stale,'unavailable_actor':bool(d.get('unavailable_actors')),
                      'unavailable_target':bool(d.get('unavailable_targets')),'fallback':d.get('origin') in ('validation_fallback','format_fallback'),
                      'native_submitted':d.get('submitted_commands',0),'native_accepted':d.get('accepted_commands',0),
                      'deduplicated_actors':len(d.get('deduplicated_actors',[])),'model_error':bool(ans['error'])})
    check(windows==rr['observed_in_flight'] and sum(x['native_accepted'] for x in array)==sum(native['accepted_policy_commands']),'Native and host counts differ')
    for player in (1,2):
        player_calls=sorted((c for c in calls if c['player']==player),key=lambda x:x['issued'])
        for left,right in zip(player_calls,player_calls[1:]):
            check(right['source_tick']>left['source_tick'],'Repeated squad query in same check')
            if ismodel: check(model_files[left['id']]['response_finished_monotonic']<=right['issued'],'Overlapping requests for same squad')
    start=setup['start_loop']; cut=start+64
    check(all(c['source_tick']==(c['source_loop']-start)//16 and c['source_tick']>=0 for c in calls),'Incorrect source-frame interval')
    opening=[c for c in calls if c['model'] and start<=c['source_loop']<cut]
    crossing=next((i for i,x in enumerate(states) if x['players'][0]['game_loop']>=cut),None)
    opening_intact=crossing is not None and all(not s['terminal'] and all(
        sum(u['side']=='friendly' and u['health']>0 for u in p['units'])==expected
        for p,expected in zip(s['players'],(2,1))) for s in states[:crossing+1])
    squad_exposure=0
    for left,right in zip(states,states[1:]):
        dt=min(560,right['players'][0]['game_loop']-setup['start_loop'])-min(560,left['players'][0]['game_loop']-setup['start_loop'])
        check(dt>=0,'Game clock reversed')
        squad_exposure+=dt*sum(any(u['side']=='friendly' and u['health']>0 for u in p['units']) for p in left['players'])
    delayed_errors={(p['game_loop'],e['unit_tag'],e['ability_id'],e['result']) for row in events if row['type']=='native_events' for p in row['players'] for e in p['action_errors']}
    won=end['kind']=='cooperative_elimination' and end['winner']=='agents'
    check(won==rr['won'],'Win marker differs')
    return {'arm':rr['arm'],'context':rr['context'],'won':won,'terminal':end['kind'],'timeout':end['kind']=='game_time_limit',
            'opening_calls':len(opening),'opening_intact':opening_intact,
            'deaths':sum(own),'deaths_p1':own[0],'deaths_p2':own[1],'enemy_deaths':kills,'start_loop':setup['start_loop'],
            'loops':loops,'active_squad_loops':squad_exposure,'model_calls':len(model_files),'in_flight_clock_proofs':windows,
            'free_active_checks':free_active,'active_checks_without_query':free_active-len(model_files) if ismodel else None,
            'late_native_action_errors':len(delayed_errors),'fingerprint':init['fingerprint'],'map_hash':read(g/'map.json')['derived_sha256'],
            'max_initial_displacement':rr['max_displacement_from_previous_arms'],'records':array}


def quantile(xs,q):
    if not xs: return None
    xs=sorted(xs); t=q*(len(xs)-1); i=int(t); return round(xs[i]+(t-i)*(xs[min(i+1,len(xs)-1)]-xs[i]),3)


def arm_summary(games):
    data=[r for g in games for r in g['records']]; lat=[r['http_s'] for r in data if r['http_s'] is not None]; age=[r['age_at_validation'] for r in data if r['age_at_validation'] is not None]
    execage=[e['age'] for r in data for e in r['native_execution']]; calls=sum(g['model_calls'] for g in games)
    tokens=[r['prompt']+r['out'] for r in data if r['prompt'] is not None and r['out'] is not None]
    noninitial=[r for r in data if r['ticks_since_previous_query'] is not None]
    return {'games':len(games),'wins':sum(g['won'] for g in games),'timeouts':sum(g['timeout'] for g in games),
            'deaths':sum(g['deaths'] for g in games),'deaths_by_squad':[sum(g['deaths_p1'] for g in games),sum(g['deaths_p2'] for g in games)],
            'enemy_deaths':sum(g['enemy_deaths'] for g in games),'requests':calls,'tokens':sum(tokens) if calls==len(tokens) else None,
            'prompt_tokens':sum(r['prompt'] or 0 for r in data) if calls==len(tokens) else None,
            'output_tokens':sum(r['out'] or 0 for r in data) if calls==len(tokens) else None,
            'request_seconds_sum':round(sum(lat),3),'median_http_s':quantile(lat,.5),'p95_http_s':quantile(lat,.95),
            'median_validation_age_loops':quantile(age,.5),'p95_validation_age_loops':quantile(age,.95),
            'ages_measured':len(age),'aged_at_least_16':sum(t>=16 for t in age),
            'echo_ages_measured':len(execage),'median_execution_age_loops':quantile(execage,.5),'p95_execution_age_loops':quantile(execage,.95),
            'policy_choices':len(data),'checked_command_intents':sum(r['command_intent'] and r['age_at_validation'] is not None for r in data),
            'unavailable_commands':sum(r['stale'] for r in data),'unavailable_actor':sum(r['unavailable_actor'] for r in data),
            'unavailable_target':sum(r['unavailable_target'] for r in data),'terminal_discards':sum(r['late'] for r in data),
            'fallbacks':sum(r['fallback'] for r in data),'submitted':sum(r['native_submitted'] for r in data),'accepted':sum(r['native_accepted'] for r in data),
            'deduplicated_actors':sum(r['deduplicated_actors'] for r in data),'model_errors':sum(r['model_error'] for r in data),
            'native_late_errors':sum(g['late_native_action_errors'] for g in games),'clock_proofs':sum(g['in_flight_clock_proofs'] for g in games),
            'two_observation_clock_proofs':sum((r['native_loops_strictly_inside_request'] or 0)>0 for r in data),
            'noninitial_queries':len(noninitial),'requests_with_four_or_more_ticks_since_last':sum(r['ticks_since_previous_query']>=4 for r in noninitial),
            'free_active_checks':sum(g['free_active_checks'] for g in games) if calls else None,
            'active_checks_without_query':sum(g['active_checks_without_query'] for g in games) if calls else None,
            'trigger_counts':dict(Counter(reason for r in data for reason in r['trigger_reasons'])),
            'requests_per_live_squad_game_second':round(calls/(sum(g['active_squad_loops'] for g in games)/22.4),4),
            'nominal_game_seconds':round(sum(min(g['loops'],560) for g in games)/22.4,2)}


def summarize(base,require_complete=True):
    cfg=read(base/'plan.json'); m=read(base/'manifest.json'); check(sha(base/'plan.json')==m['plan_sha256'],'Changed plan')
    for f,h in m['source_sha256'].items(): check(sha(base/'source'/f)==h,'Changed source '+f)
    check(sha(base/'protocol.md')==cfg['protocol_sha256'],'Changed protocol')
    supplied=read(base/'model.json')['cached_model']; check(supplied['digest'].removeprefix('sha256:')==cfg['model']['digest'] and supplied['name']==cfg['model']['name'],'Wrong model identity')
    check(read(base/'server_executable.json')['sha256']==cfg['model']['server_executable_sha256'] and read(base/'model_preflight.json')['passed'],'Model preflight mismatch')
    check(read(base/'runtime.json')['image_id']==m['expected_image_id'],'Wrong native image')
    games=[]; pairs=[]; q=read(base/'qualification.json'); check(q['passed'],'Qualification gate failed')
    qualified=[]
    for c in cfg['qualification']:
        for arm in c['arm_order']:
            qr=per_game(base/'qualification'/c['context_id']/arm,c); qs=arm_summary([qr]);qualified.append(qs|{'method':arm})
            if arm!='script':check(qs['two_observation_clock_proofs'] and qs['requests'] and qs['tokens'] is not None and not qs['model_errors'],'Raw qualification failed')
    for c in cfg['evaluation']:
        paths=[base/'evaluation'/c['context_id']/a for a in c['arm_order']]
        if not all((g/'result.json').is_file() for g in paths):
            if require_complete: raise ValueError('Incomplete block '+c['context_id'])
            continue
        rs={}
        for g in paths:
            r=per_game(g,c);rs[r['arm']]=r;games.append(r)
        check(len({v['map_hash'] for v in rs.values()})==1,'Native fixture differs within block')
        d,e,s=rs['dense'],rs['event'],rs['script']
        pairs.append({'context':c['context_id'],'exact_start':len({v['fingerprint'] for v in rs.values()})==1,
                      'max_initial_displacement':max(v['max_initial_displacement'] for v in rs.values()),
                      'calls_dense':d['model_calls'],'calls_event':e['model_calls'],'deaths_dense':d['deaths'],'deaths_event':e['deaths'],
                      'wins_dense':int(d['won']),'wins_event':int(e['won']),'wins_script':int(s['won']),'deaths_script':s['deaths'],
                      'more_losses':e['deaths']>d['deaths'],'new_failure':d['won'] and not e['won'],
                      'same_outcome_and_squad_losses':(d['won'],d['terminal'],d['deaths_p1'],d['deaths_p2'])==(e['won'],e['terminal'],e['deaths_p1'],e['deaths_p2'])})
    check(bool(games),'No complete live blocks')
    a={k:arm_summary([g for g in games if g['arm']==k]) for k in ('dense','event','script')}
    if require_complete:
        expected={(phase,c['context_id'],a) for phase in ('qualification','evaluation') for c in cfg[phase] for a in c['arm_order']}
        n=len(expected); scored=sum(phase=='evaluation' for phase,_,_ in expected)
        run=read(base/'campaign.json');check(run['status']=='complete' and not run['cleanup_errors'] and run['completed']==run['attempted']==n,'Campaign incomplete')
        for f in ('attempts.jsonl','completed.jsonl'):
            log=rows(base/f);check(len(log)==n and {(r['phase'],r['context'],r['arm']) for r in log}==expected,'Missing or extra attempts')
        check(len(games)==scored,'Wrong scored game count')
        if cfg.get('study')=='live_opening_confirmation':
            check(n==scored==72 and q.get('mode')=='previous_live_qualification' and q.get('passed') and all(q['gates'].values()),'Incorrect confirmation qualification')
            lock=read(base/'lock.json');check(m['lock_sha256']==sha(base/'lock.json') and lock['plan_sha256']==sha(base/'plan.json'),'Changed confirmation lock')
            check(all(sha(base/name)==digest for name,digest in lock['analysis_sha256'].items()),'Changed analysis file')
            check(all(g['records'] and not any(r['model_error'] for r in g['records']) and all(r['prompt'] is not None and r['out'] is not None for r in g['records']) and any((r['native_loops_strictly_inside_request'] or 0)>0 for r in g['records']) for g in games if g['arm']!='script'),'Invalid live model telemetry')

    comparisons={'blocks':len(pairs),'exact_starts':sum(p['exact_start'] for p in pairs),'same_outcome_and_squad_losses':sum(p['same_outcome_and_squad_losses'] for p in pairs),
                 'event_more_losses':sum(p['more_losses'] for p in pairs),'event_fewer_losses':sum(p['deaths_event']<p['deaths_dense'] for p in pairs),
                 'event_new_failures':sum(p['new_failure'] for p in pairs),'event_new_wins':sum(p['wins_event']>p['wins_dense'] for p in pairs),
                 'harmful_on_either_endpoint':sum(p['more_losses'] or p['new_failure'] for p in pairs),
                 'fewer_calls_pairs':sum(p['calls_event']<p['calls_dense'] for p in pairs),
                 'equal_calls_pairs':sum(p['calls_event']==p['calls_dense'] for p in pairs),
                 'request_reduction_pct':round(100*(1-a['event']['requests']/a['dense']['requests']),2),
                 'token_reduction_pct':round(100*(1-a['event']['tokens']/a['dense']['tokens']),2) if a['dense']['tokens'] and a['event']['tokens'] is not None else None}
    if len(pairs)>1:
        leave_out=[100*(1-(a['event']['requests']-p['calls_event'])/(a['dense']['requests']-p['calls_dense'])) for p in pairs]
        comparisons['descriptive_leave_one_setup_out_request_reduction_pct']=[round(min(leave_out),2),round(max(leave_out),2)]
    return {'arms':a,'paired':comparisons,'pairs':pairs,'qualification':qualified},games


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('campaign',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    stats,games=summarize(a.campaign)
    if a.out:
        a.out.mkdir(exist_ok=True,parents=True)
        (a.out/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
        for name,records in [('pairs',stats['pairs']),('games',[{k:v for k,v in g.items() if k!='records'} for g in games]),
                             ('responses',[{'context':g['context'],'method':g['arm'],**r} for g in games for r in g['records']])]:
            with (a.out/(name+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print(json.dumps({k:v for k,v in stats.items() if k!='pairs'},indent=2))


if __name__=='__main__': main()
