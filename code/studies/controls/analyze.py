"""Tally the control games from the run folders or from the saved table.

    python3 code/studies/controls/analyze.py [RUN_FOLDER FOLLOWUP_FOLDER SECOND_FOLLOWUP_FOLDER]

A controller played again in a later folder is listed with the suffix _recheck or _recheck2.
"""
import csv
import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPEATS = HERE.parent / 'repeats/games.csv'
FIELDS = ('pass', 'context', 'geometry', 'gap', 'arm', 'won', 'timeout', 'deaths', 'replies', 'attack', 'move',
          'continue', 'attack_accepted', 'attack_held', 'attack_pursued', 'attack_already_running',
          'attack_after_end', 'attack_other', 'game_loops')


def fate(row):
    """Classify what happened to one ATTACK order."""
    d = row.get('dispatch') or {}
    if row['status'] == 'discarded_after_terminal':
        return 'attack_after_end'
    if d.get('pursuit'):
        return 'attack_pursued'
    if d.get('origin') == 'validation_fallback':
        return 'attack_held'
    if row['status'] == 'continued_without_command':
        return 'attack_already_running'
    if row['status'] in ('accepted', 'accepted_pruned'):
        return 'attack_accepted'
    return 'attack_other'


def extract(runs):
    games = []
    attempts = [(run, json.loads(line)) for run in runs for line in (run / 'attempts.jsonl').read_text().splitlines()]
    for run, a in attempts:
        folder = run / 'games' / f"pass_{a['pass']}" / a['context'] / a['arm']
        row = dict.fromkeys(FIELDS, '')
        row.update({k: a[k] for k in ('pass', 'context', 'geometry', 'gap', 'arm')})
        if (folder / 'result.json').exists():
            r = json.loads((folder / 'result.json').read_text())
            rows = [json.loads(t) for t in (folder / 'responses.jsonl').read_text().splitlines()]
            kinds = Counter((x['choice'] or '').split('_')[0] for x in rows)
            fates = Counter(fate(x) for x in rows if (x['choice'] or '').startswith('ATTACK'))
            row.update(won=int(r['won']), timeout=int(r['terminal']['kind'] == 'game_time_limit'),
                       deaths=sum(r['deaths']), replies=len(rows), attack=kinds['ATTACK'], move=kinds['MOVE'],
                       game_loops=r['game_loops'], **{'continue': kinds['CONTINUE']},
                       **{k: fates[k] for k in FIELDS if k.startswith('attack_')})
        earlier = {x['arm'] for other, x in attempts if runs.index(other) < runs.index(run)}
        if a['arm'] in earlier:
            row['arm'] += '_recheck' + ('' if runs.index(run) == 1 else str(runs.index(run)))
        games.append(row)
    with (HERE / 'games.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(games)


def sign_test(more, fewer):
    """Exact two-sided sign test for counts of layouts favoring each side."""
    n = more + fewer
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(more, fewer) + 1)) / 2 ** n)


def by_layout(rows):
    wins = Counter()
    for r in rows:
        wins[r['geometry']] += int(r['won'])
    return wins


def compare(a, b):
    x, y = by_layout(a), by_layout(b)
    layouts = sorted(set(x) | set(y) | {r['geometry'] for r in a + b})
    more = sum(x[g] > y[g] for g in layouts)
    fewer = sum(x[g] < y[g] for g in layouts)
    return {'first_ahead': more, 'second_ahead': fewer, 'equal': len(layouts) - more - fewer,
            'sign_test_p': round(sign_test(more, fewer), 5)}


def summarize(games, reference):
    done = [g for g in games if g['won'] != '']
    result = {'attempted': len(games), 'with_outcome': len(done), 'controllers': {}}
    for arm in dict.fromkeys(g['arm'] for g in games):
        rows = [g for g in done if g['arm'] == arm]
        passes = sorted({g['pass'] for g in rows})
        entry = {'wins': sum(int(g['won']) for g in rows), 'games': len(rows),
                 'wins_by_pass': {p: sum(int(g['won']) for g in rows if g['pass'] == p) for p in passes},
                 'timeouts': sum(int(g['timeout']) for g in rows), 'deaths': sum(int(g['deaths']) for g in rows),
                 'wins_by_gap': {gap: [sum(int(g['won']) for g in rows if g['gap'] == gap), sum(g['gap'] == gap for g in rows)]
                                 for gap in sorted({g['gap'] for g in rows})}}
        for key in FIELDS:
            if key in ('replies', 'attack', 'move', 'continue') or key.startswith('attack_'):
                entry[key] = sum(int(g[key] or 0) for g in rows)
        result['controllers'][arm] = entry
    arms = {arm: [g for g in done if g['arm'] == arm] for arm in result['controllers']}
    pairs = [('repeat_script', 'repeat_vlm'), ('repeat_script', 'none'), ('script_delay', 'repeat_script'), ('script_delay', 'repeat_vlm'), ('vlm_pursue', 'repeat_vlm'),
             ('vlm_pursue', 'repeat_script'), ('repeat_vlm', 'none'), ('script_delay', 'none'), ('vlm_pursue', 'script_delay'),
             ('script_delay_pursue', 'script_delay'), ('script_delay_pursue', 'vlm_pursue'),
             ('script_delay_pursue', 'repeat_script'), ('script_delay_pursue', 'none'),
             ('repeat_script', 'script_yoked'), ('repeat_vlm', 'script_yoked'), ('vlm_pursue', 'script_yoked_pursue'),
             ('script_yoked_pursue', 'script_yoked'), ('script_yoked', 'none'), ('script_yoked', 'script_delay'),
             ('repeat_script', 'script_yoked_pursue')]
    arms.update(repeat_script=[g for g in reference if g['arm'] == 'script' and g['won'] != ''],
                repeat_vlm=[g for g in reference if g['arm'] == 'dense' and g['won'] != ''])
    result['by_layout'] = {f'{a} vs {b}': compare(arms[a], arms[b]) for a, b in pairs if arms.get(a) and arms.get(b)}
    return result


def load(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    if len(sys.argv) > 1:
        extract([Path(x) for x in sys.argv[1:]])
    plan = json.loads((HERE.parent / 'realtime/confirmation/plan.json').read_text())
    layout = {c['context_id']: str(c['geometry_index']) for c in plan['evaluation']}
    reference = [dict(g, geometry=layout[g['context']]) for g in load(REPEATS)]
    print(json.dumps(summarize(load(HERE / 'games.csv'), reference), indent=2))


if __name__ == '__main__':
    main()
