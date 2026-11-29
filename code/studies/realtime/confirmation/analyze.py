"""Recount opening requests and bound missing outcomes from the 72 published attempt rows."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ('dense', 'event', 'script')


def number(value):
    return None if value in (None, '') else int(value)


def count_changes(deltas):
    return dict(Counter('missing' if v is None else 'fewer' if v < 0 else 'more' if v > 0 else 'same'
                        for v in deltas))


def difference(left, right):
    return None if left is None or right is None else right-left


def reduction(frequent, event):
    return round(100*(frequent-event)/frequent, 2) if frequent else None


def calculate(plan, games):
    expected = [(c['context_id'], arm) for c in plan['evaluation'] for arm in c['arm_order']]
    if len(expected) != 72 or [(g['context'], g['arm']) for g in games] != expected:
        raise ValueError('Expected all 72 attempts in registered order')
    for g in games:
        status = g['status']
        losses, first, second, failure, calls = [number(g[k]) for k in ('deaths','deaths_p1','deaths_p2','failure','model_calls')]
        if status == 'complete':
            if (first not in (0,1,2) or second not in (0,1) or losses!=first+second or failure not in (0,1)
                    or calls is None or calls<int(g['opening_calls'])):
                raise ValueError('Missing or inconsistent completed outcome')
        elif status!='roster interruption' or any(v is not None for v in (losses,first,second,failure,calls)):
            raise ValueError('Interrupted final outcomes must be missing')
    index = {(g['context'], g['arm']): g for g in games}
    pairs = []
    for c in plan['evaluation']:
        d, e, s = (index[c['context_id'], arm] for arm in METHODS)
        row = {'context': c['context_id'], 'geometry': c['geometry_index'], 'seed': c['seed']}
        for method, g in (('frequent', d), ('event', e), ('script', s)):
            for target, field in [('opening','opening_calls'), ('opening_tokens','opening_tokens'),
                                  ('opening_intact','opening_intact'), ('all_calls','model_calls'),
                                  ('losses','deaths'), ('failures','failure')]:
                row[f'{target}_{method}'] = number(g[field])
        for v in ('opening','losses','failures'):
            row['change_'+v] = difference(row[v+'_frequent'], row[v+'_event'])
        row['both_model_outcomes'] = row['change_losses'] is not None and row['change_failures'] is not None
        row['all_three_outcomes'] = row['both_model_outcomes'] and row['losses_script'] is not None
        pairs.append(row)

    paired = [p for p in pairs if p['both_model_outcomes']]
    intact = [p for p in pairs if p['opening_intact_frequent']==p['opening_intact_event']==1]
    if any(p['change_opening'] is None for p in pairs):
        raise ValueError('Opening coverage incomplete. Cannot score all registered openings.')
    arms = {}
    for arm in METHODS:
        rs = [g for g in games if g['arm']==arm]
        complete = [g for g in rs if g['status']=='complete']
        missing = len(rs)-len(complete)
        losses = sum(int(g['deaths']) for g in complete)
        failures = sum(int(g['failure']) for g in complete)
        def bounds(observed, maximum):
            return [observed, observed+maximum*missing]
        arms[arm] = {'completed': len(complete), 'missing_outcomes':missing,
                     'opening_calls':sum(int(g['opening_calls']) for g in rs),
                     'opening_tokens':sum(int(g['opening_tokens']) for g in rs),
                     'intact_openings':sum(int(g['opening_intact']) for g in rs),
                     'losses_range':bounds(losses,3), 'failures_range':bounds(failures,1)}
    d,e = arms['dense'], arms['event']
    summary = {'arms':arms,'opening_reduction_pct':reduction(d['opening_calls'],e['opening_calls']),
               'opening_token_reduction_pct':reduction(d['opening_tokens'],e['opening_tokens']),
               'opening_changes':count_changes([p['change_opening'] for p in pairs]),
               'intact_pairs':len(intact), 'intact_opening_calls':{arm:sum(p['opening_'+arm] for p in intact) for arm in ('frequent','event')},
               'model_pairs':len(paired), 'three_arm_sets':sum(p['all_three_outcomes'] for p in pairs),
               'loss_changes':count_changes([p['change_losses'] for p in pairs]),
               'failure_changes':count_changes([p['change_failures'] for p in pairs]),
               'worse_on_either':sum(p['change_losses']>0 or p['change_failures']>0 for p in paired),
               'worse_on_both':sum(p['change_losses']>0 and p['change_failures']>0 for p in paired),
               'either_squad_lost_more':sum(any(int(index[p['context'],'event'][k])>int(index[p['context'],'dense'][k])
                                                for k in ('deaths_p1','deaths_p2')) for p in paired)}
    summary['strict_no_pair_worse'] = False if summary['worse_on_either'] or e['opening_calls']>=d['opening_calls'] else (True if len(paired)==24 else None)
    ranges = [e['losses_range'],d['losses_range'],e['failures_range'],d['failures_range']]
    el,dl,ef,df = ranges
    summary['aggregate_no_worse'] = (False if e['opening_calls']>=d['opening_calls'] or el[0]>dl[1] or ef[0]>df[1]
                                      else True if el[1]<=dl[0] and ef[1]<=df[0] else None)
    summary['matched_model_totals'] = {arm:{k:sum(p[k+'_'+arm] for p in paired)
                                         for k in ('opening','all_calls','losses','failures')} for arm in ('frequent','event')}
    total = summary['matched_model_totals']
    summary['matched_whole_game_reduction_pct'] = reduction(total['frequent']['all_calls'],total['event']['all_calls'])
    geom = {}
    for g in sorted({p['geometry'] for p in pairs}):
        subset = [p for p in pairs if p['geometry']==g]
        geom[g] = [sum(p['opening_'+arm] for p in subset) for arm in ('frequent','event')]
    summary['opening_by_geometry'] = geom
    leave = [reduction(d['opening_calls']-a,e['opening_calls']-b) for a,b in geom.values()]
    summary['leave_one_geometry_out_pct'] = [min(leave),max(leave)]
    if all('session' in g for g in games):
        sessions = {}
        for p in pairs:
            label = ','.join(sorted({str(index[p['context'],m]['session']) for m in ('dense','event')}))
            row = sessions.setdefault(label, {'setups':0,'frequent':0,'event':0})
            row['setups']+=1
            row['frequent']+=p['opening_frequent']
            row['event']+=p['opening_event']
        summary['opening_by_session'] = sessions
    return summary,pairs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', type=Path, default=HERE/'games.csv')
    args = parser.parse_args()
    with args.games.open(newline='') as f:
        summary, _ = calculate(json.loads((HERE/'plan.json').read_text()), list(csv.DictReader(f)))
    print(json.dumps(summary, indent=2))
