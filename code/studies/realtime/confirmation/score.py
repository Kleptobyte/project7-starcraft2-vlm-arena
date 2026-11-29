"""Score the registered opening window and final outcomes from per-game records."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


def flag(x):
    if x in (True, 'True', '1', 1): return True
    if x in (False, 'False', '0', 0): return False
    raise ValueError(f'Invalid flag: {x}')


def score(plan, games):
    if plan.get('opening_loops')!=64 or len(plan['evaluation'])!=24:
        raise ValueError('Expected the registered 24-setup, 64-loop panel')
    index={(r['context'],r['arm']):r for r in games}
    wanted={(c['context_id'],a) for c in plan['evaluation'] for a in ('dense','event','script')}
    if len(games)!=len(index) or set(index)!=wanted: raise ValueError('Missing, duplicate or extra games')
    pairs=[]; arms={}; geometry=defaultdict(lambda:[0,0])
    for method in ('dense','event','script'):
        r=[g for g in games if g['arm']==method]
        total=lambda k:sum(int(g[k]) for g in r)
        arms[method]={'games':len(r),'opening_calls':total('opening_calls'),'later_calls':total('model_calls')-total('opening_calls'),
                      'all_calls':total('model_calls'),'wins':sum(flag(g['won']) for g in r),'friendly_deaths':total('deaths'),
                      'failures':sum(not flag(g['won']) for g in r),'squad_deaths':[total('deaths_p1'),total('deaths_p2')],
                      'openings_intact':sum(flag(g['opening_intact']) for g in r)}
    for c in plan['evaluation']:
        name=c['context_id']; geom=c['geometry_index']; d,e,s=[index[name,a] for a in ('dense','event','script')]
        a,b=int(d['opening_calls']),int(e['opening_calls']); geometry[geom][0]+=a;geometry[geom][1]+=b
        ld,le=int(d['deaths']),int(e['deaths']); wd,we=flag(d['won']),flag(e['won'])
        p={'context':name,'geometry':geom,'seed':c['seed'],'opening_frequent':a,'opening_event':b,
           'later_frequent':int(d['model_calls'])-a,'later_event':int(e['model_calls'])-b,
           'opening_intact_both':flag(d['opening_intact']) and flag(e['opening_intact']),
           'losses_frequent':ld,'losses_event':le,'losses_script':int(s['deaths']),
           'win_frequent':wd,'win_event':we,'win_script':flag(s['won']),'extra_loss':le>ld,'new_failure':wd and not we,
           'any_squad_extra_loss':any(int(e[k])>int(d[k]) for k in ('deaths_p1','deaths_p2'))}
        pairs.append(p)
    d,e=arms['dense'],arms['event']; a,b=d['opening_calls'],e['opening_calls']
    if not a: raise ValueError('No frequent opening requests')
    harm=sum(p['extra_loss'] or p['new_failure'] for p in pairs)
    intact=[p for p in pairs if p['opening_intact_both']]
    leave=[100*(1-(b-v[1])/(a-v[0])) for v in geometry.values()]
    return {'arms':arms,'opening_reduction_pct':round(100*(1-b/a),2),'whole_game_reduction_pct':round(100*(1-e['all_calls']/d['all_calls']),2),
            'opening_saves':b<a,'aggregate_no_worse':b<a and e['friendly_deaths']<=d['friendly_deaths'] and e['failures']<=d['failures'],
            'strict_no_pair_worse':b<a and harm==0,'pairs_with_either_harm':harm,
            'pairs_with_more_losses':sum(p['extra_loss'] for p in pairs),'pairs_with_fewer_losses':sum(p['losses_event']<p['losses_frequent'] for p in pairs),
            'new_failures':sum(p['new_failure'] for p in pairs),'new_wins':sum(p['win_event'] and not p['win_frequent'] for p in pairs),
            'pairs_with_any_squad_extra_loss':sum(p['any_squad_extra_loss'] for p in pairs),
            'opening_counts_by_pair':dict(Counter('fewer' if p['opening_event']<p['opening_frequent'] else 'more' if p['opening_event']>p['opening_frequent'] else 'equal' for p in pairs)),
            'intact_pairs':len(intact),'intact_opening_calls':{t:sum(p['opening_'+t] for p in intact) for t in ('frequent','event')},
            'opening_by_geometry':dict(sorted(geometry.items())),'leave_one_geometry_out_pct':[round(min(leave),2),round(max(leave),2)],'pairs':pairs}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    parser.add_argument('--plan',type=Path,default=here/'plan.json');parser.add_argument('--games',type=Path,default=here/'games.csv')
    args=parser.parse_args()
    with args.games.open(newline='') as f: games=list(csv.DictReader(f))
    print(json.dumps(score(json.loads(args.plan.read_text()),games),indent=2))
