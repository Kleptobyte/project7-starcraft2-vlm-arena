"""Extract registered openings and verified outcomes from the two native run directories."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
native = runpy.run_path(str(HERE.parent/'reproduce.py'))
calculate = runpy.run_path(str(HERE/'analyze.py'))['calculate']
read, lines, digest, check = (native[k] for k in ('read', 'rows', 'sha', 'check'))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def table(path, records):
    columns = list(dict.fromkeys(k for row in records for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def phase_info(base, plan, lock):
    manifest = read(base/'manifest.json')
    check(digest(base/'plan.json')==manifest['plan_sha256']==lock['plan_sha256'], 'Plan digest')
    check(digest(base/'protocol.md')==lock['protocol_sha256'] and digest(base/'lock.json')==digest(HERE/'lock.json')==manifest['lock_sha256'], 'Protocol digest')
    check(all(digest(base/k)==v for k,v in lock['analysis_sha256'].items()), 'Scoring source')
    check(all(digest(base/'source'/k)==v for k,v in manifest['source_sha256'].items()), 'Native source changed')
    model = read(base/'model.json')['cached_model']
    check(model['digest'].removeprefix('sha256:')==plan['model']['digest'] and model['name']==plan['model']['name'], 'Model identity')
    check(read(base/'server_executable.json')['sha256']==plan['model']['server_executable_sha256']
          and read(base/'model_preflight.json')['passed'], 'Server and schema')
    image = read(base/'runtime.json')['image_id']
    q = read(base/'qualification.json')
    check(image==manifest['expected_image_id'] and q['passed'] and all(q['gates'].values()), 'Native qualification')
    end = read(base/'campaign.json')
    check(not end['cleanup_errors'] and end['vm_stopped_by_runner'] and end['owned_server_stopped'], 'Owned resource cleanup')
    attempts = lines(base/'attempts.jsonl')
    check(end['attempted']==len(attempts) and end['completed']==len(lines(base/'completed.jsonl')), 'Attempt record')
    return dict(started_utc=manifest['created_utc'], finished=end, model_digest=model['digest'], native_image=image,
                source_sha256=manifest['source_sha256'], qualification=q['gates'], server_sha256=plan['model']['server_executable_sha256'],
                attempt_log_sha256=digest(base/'attempts.jsonl'), complete_log_sha256=digest(base/'completed.jsonl'),
                manifest_sha256=digest(base/'manifest.json')), attempts


def observations(game, ctx, method):
    events = lines(game/'environment.jsonl')
    setup = next(r for r in events if r['type']=='setup')
    states = [r for r in events if r['type']=='state']
    start = setup['start_loop']
    check(setup['realtime'] and setup['seed']==ctx['seed'] and states[0]['players'][0]['game_loop']==start, 'Initial observation')
    for units, hp in zip(setup['initial_owned_units'],(ctx['expected_friendly_hp_by_spawn'],ctx['expected_enemy_hp_by_spawn'])):
        check([u['health'] for u in sorted(units,key=lambda u:u['spawn_slot'])]==hp, 'Initial health')
    init = read(game/'initial.json')
    fingerprint = hashlib.sha256(json.dumps(init['canonical'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    check(init['ok'] and fingerprint==init['fingerprint'], 'Physical start')
    env = read(game/'environment_summary.json')
    check(env['realtime'] and env['enemy_action_commands_sent']==0 and env['replay']['sha256']==digest(game/'match.SC2Replay'), 'Replay')
    check(not read(game/'cleanup.json')['errors'], 'Cleanup')
    issues = [(r['game_loop'],u) for r in events if r.get('roster_initialized')
              for u in r['nonroster_units'] if u['unit_type']!=18 and u['health']>0]
    first_bad_loop = min((t for t,_ in issues), default=None)
    boundary = next((i for i,r in enumerate(states) if r['players'][0]['game_loop']>=start+64),None)
    if first_bad_loop is not None:
        check(boundary is not None and states[boundary]['players'][0]['game_loop']<first_bad_loop, 'Roster interruption before the opening could be verified')
    else:
        check(states[-1]['terminal'] is not None, 'No final outcome or roster interruption')
    intact = boundary is not None and all(not s['terminal'] and all(sum(u['side']=='friendly' and u['health']>0 for u in p['units'])==n
                                                for p,n in zip(s['players'], (2,1))) for s in states[:boundary+1])
    issued = lines(game/'issued.jsonl')
    ids = {q['id'] for q in issued}
    check(len(ids)==len(issued) and all(q['source_tick']==(q['source_loop']-start)//16>=0 and q['model']==(method!='script') for q in issued),'Issue ledger')
    replies = {q['id']:q for q in lines(game/'responses.jsonl')}
    saved = {}
    raw_index = []
    for f in sorted((game/'model_requests').glob('*.json')):
        m = read(f)
        check(m['request_id'] not in saved and m['request_id'] in ids,'Model file ID')
        saved[m['request_id']]=m
        raw_index.append((f.name,digest(f)))
    frames = {(p['game_loop'],i,p['frame']):p['frame_sha256'] for s in states for i,p in enumerate(s['players'],1)}
    rules = {(r['player'],r['tick']) for r in lines(game/'checks.jsonl') if r['trigger']['query'] and r['tick']<4}
    initial_issues = [q for q in issued if q['source_loop']<start+64]
    check(rules=={(q['player'],q['source_tick']) for q in initial_issues}, 'Opening rule/issue disagreement')
    opening = [q for q in initial_issues if q['model']]
    opening_tokens = 0
    for q in opening:
        m,r = saved[q['id']],replies[q['id']]
        check(q['frame_sha256']==digest(game/q['frame'])==frames[q['source_loop'],q['player'],q['frame']]==m['input_frame_sha256'], 'Opening image')
        check(m['realtime'] and m['observation_mode']=='image-and-state' and m['behavior_profile']=='none'
              and m['error'] is None and m['selected_choice']==r['choice'] and m['source_loop']==r['source_loop']==q['source_loop'],'Opening reply')
        tokens=m['response']['prompt_eval_count']+m['response']['eval_count']
        check(tokens==r['prompt_tokens']+r['output_tokens'],'Opening tokens')
        opening_tokens+=tokens
    sources = {'native_log_sha256':digest(game/'environment.jsonl'),'initial_sha256':fingerprint,
               'fixture_sha256':setup['fixture_sha256'],'issued_sha256':digest(game/'issued.jsonl'),
               'responses_sha256':digest(game/'responses.jsonl'),'model_file_index_sha256':hashlib.sha256(json.dumps(raw_index,separators=(',',':')).encode()).hexdigest(),
               'replay_sha256':env['replay']['sha256'],'cleanup_sha256':digest(game/'cleanup.json')}
    opening_row = {'opening_calls':len(opening),'opening_tokens':opening_tokens,'opening_intact':int(intact)}
    if first_bad_loop is None:
        return opening_row,sources,None,[]
    check(env['cooperative_outcome'] is None and not any(s['terminal'] for s in states) and not (game/'result.json').exists(), 'Interrupted game has final outcome')
    whom = {u['tag']:dict(owner=u['owner'],unit_type=u['unit_type'],health=u['health']) for t,u in issues if t==first_bad_loop}
    detail = {'start_loop':start,'opening_end_exclusive':start+64,'first_outside_unit_loop':first_bad_loop,
              'extra_units':list(whom.values()),'last_valid_observation_loop':states[-1]['players'][0]['game_loop'],
              'issued_model_calls_before_stop':sum(q['model'] for q in issued),'stored_model_responses_before_shutdown':len(saved),
              'native_outcome':env['cooperative_outcome'],'replay_sha256':sources['replay_sha256']}
    partial=[]
    for q in issued:
        model=saved.get(q['id'],{}); reply=replies.get(q['id'],{}); dispatch=reply.get('dispatch') or {}
        check(q['frame_sha256']==digest(game/q['frame'])==frames[q['source_loop'],q['player'],q['frame']], 'Partial game image')
        if model:
            check(model['source_loop']==q['source_loop'] and model['input_frame_sha256']==q['frame_sha256'],'Partial game model input')
        raw=model.get('response') or {}
        measured=((model['response_finished_monotonic']-model['request_started_monotonic']) if model else None)
        partial.append(dict(id=q['id'],player=q['player'],source_loop=q['source_loop'],source_tick=q['source_tick'],
                            choice=reply.get('choice',model.get('selected_choice')),http_s=reply.get('http_seconds',measured),
                            prompt=reply.get('prompt_tokens',raw.get('prompt_eval_count')),out=reply.get('output_tokens',raw.get('eval_count')),
                            status=reply.get('status','dispatch unrecorded at interruption'),
                            age_at_validation=dispatch.get('observation_age_at_validation_loops'),
                            model_error=bool(model.get('error')) if model else None,
                            command_intent=bool(reply['intent']) if reply else None,
                            native_submitted=dispatch.get('submitted_commands'),native_accepted=dispatch.get('accepted_commands'),
                            stale=bool(dispatch.get('unavailable_actors') or dispatch.get('unavailable_targets')) if dispatch else None))
    return opening_row,sources,detail,partial


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('first',type=Path);p.add_argument('remainder',type=Path);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();plan=read(HERE/'plan.json');lock=read(HERE/'lock.json')
    archive=[args.first,args.remainder];ordered=[];segments=[]
    for n,b in enumerate(archive):
        info,attempts=phase_info(b,plan,lock);segments.append(info)
        ordered.extend((r['context'],r['arm'],n) for r in attempts)
    expected=[(c['context_id'],a) for c in plan['evaluation'] for a in c['arm_order']]
    check(len(expected)==72 and [(name,a) for name,a,_ in ordered]==expected,'Expected exactly one attempt per scheduled entry')
    check(segments[0]['finished']['status']=='stopped' and segments[1]['finished']['status']=='schedule_exhausted'
          and segments[0]['source_sha256']==segments[1]['source_sha256'],'Unexpected segment status or changed sources')
    check((datetime.fromisoformat(segments[-1]['finished']['finished_utc'])-datetime.fromisoformat(segments[0]['started_utc'])).total_seconds()
          <=plan['campaign_wall_seconds'], 'Original campaign time limit')
    continued=read(archive[1]/'manifest.json')
    check(continued['original_manifest_sha256']==segments[0]['manifest_sha256']
          and continued['interruption_rule_sha256']==digest(HERE/'interruption.md')
          and continued['remaining_runner_sha256']==digest(HERE/'remaining.py')
          and segments[0]['finished']['finished_utc']<segments[1]['started_utc'],'Archive chain')
    gdata,records,sources,interruptions,full=[],[],[],[],[]
    contexts={c['context_id']:c for c in plan['evaluation']}
    for position,(name,arm,segment) in enumerate(ordered,1):
        ctx=contexts[name];g=archive[segment]/'evaluation'/name/arm
        opening,source,interrupted,partial=observations(g,ctx,arm)
        label=dict(context=name,arm=arm);sources.append({**label,**source})
        row=dict(position=position,**label,seed=ctx['seed'],geometry=ctx['geometry_index'],session=segment+1,**opening)
        for k in ('failure','deaths','deaths_p1','deaths_p2','model_calls','tokens','active_squad_loops'):
            row[k]=None
        if interrupted:
            row['status']='roster interruption'
            interruptions.append({**label,**interrupted})
            records.extend(dict(context=name,method=arm,game_status=row['status'],**r) for r in partial)
        else:
            v=native['per_game'](g,ctx);stats=native['arm_summary']([v]);full.append(v)
            check(v['opening_calls']==opening['opening_calls'] and int(v['opening_intact'])==opening['opening_intact'],'Opening cross-check')
            check(arm=='script' or (stats['two_observation_clock_proofs'] and not stats['model_errors'] and stats['tokens'] is not None),'Missing native clock or model telemetry')
            row.update(status='complete',failure=int(not v['won']),tokens=stats['tokens'])
            row.update({k:v[k] for k in ('deaths','deaths_p1','deaths_p2','model_calls','active_squad_loops')})
            records.extend({'context':name,'method':arm,'game_status':row['status'],**r} for r in v['records'])
        gdata.append(row)
    for name in contexts:
        block=[s for s in sources if s['context']==name]
        check(len({s['initial_sha256'] for s in block})==1 and len({s['fixture_sha256'] for s in block})==1,'Matched native starts')
    check(len(full)==sum(s['finished']['completed'] for s in segments) and
          len(interruptions)==1+segments[1]['finished']['roster_interruptions'],'Unreconciled interrupts')
    findings,pairs=calculate(plan,gdata)
    available={p['context'] for p in pairs if p['both_model_outcomes']}
    timing={m:native['arm_summary']([g for g in full if g['context'] in available and g['arm']==m]) for m in ('dense','event')}
    dest=args.out;dest.mkdir(parents=True,exist_ok=True)
    for name,rows in [('games',gdata),('pairs',pairs),('responses',records),('sources',sources)]:
        table(dest/(name+'.csv'),rows)
    for name,obj in [('results',findings),('timing',timing),('interruptions',interruptions)]:
        save(dest/(name+'.json'),obj)
    save(dest/'provenance.json',dict(lock_sha256=digest(HERE/'lock.json'),plan_sha256=lock['plan_sha256'],segments=segments,
         registered_protocol_commit='67967474763074a4104bc11843fcabb119f1a17d',interruption_procedure_sha256=digest(HERE/'interruption.md'),
         interruption_procedure_commit='3cfbe67428d05ff70ee826e0c822d8f4afd02b6d',
         extraction_sha256=digest(Path(__file__)),summary_code_sha256=digest(HERE/'analyze.py'),
         replay_hashes_verified=len(sources),matched_starting_states=len(contexts),
         public_file_sha256={n:digest(dest/n) for n in ('games.csv','pairs.csv','responses.csv','sources.csv','results.json','timing.json','interruptions.json')}))
    print(json.dumps({k:findings[k] for k in ('arms','model_pairs','worse_on_either','opening_reduction_pct','aggregate_no_worse','strict_no_pair_worse')},indent=2))


if __name__=='__main__':
    main()
