"""Tally the play-style matches from the run folders or from the saved table.

    python3 code/studies/match-styles/analyze.py [RUN_FOLDER ...] [--earlier FULL_MATCH_RUN_FOLDER]
"""
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
LETTER = {'ECONOMY': 'E', 'BARRACKS': 'B', 'ARMY': 'M', 'ATTACK': 'A'}
FIELDS = ('part', 'commander', 'prompt', 'seed', 'result', 'game_seconds', 'first_attack_seconds', 'marines_at_first_attack',
          'first_attack_any_seconds', 'largest_army', 'attack_choices', 'attack_below_threshold', 'choices_after_first_attack',
          'attack_after_first_attack', 'workers_at_180',
          'barracks_at_180', 'first_barracks_seconds', 'workers_at_first_barracks', 'first_state_with_workers',
          'stall', 'choices', 'sequence')
STYLES = {'rush': ('rush_1', 'rush_2', 'rush_3'), 'turtle': ('turtle_1', 'turtle_2', 'turtle_3'),
          'economy': ('economy_1', 'economy_2', 'economy_3')}
THRESHOLDS = (5, 15, 30, 40)
EARLIER = {'vlm': 'v_none', 'vlm_rush': 'v_rush_1', 'vlm_turtle': 'v_turtle_1', 'vlm_economy': 'v_economy_1'}
WORKERS = (16, 19, 22)


def threshold(prompt, kind):
    return int(prompt.rsplit('_', 1)[1]) if prompt.startswith(kind + '_') else None


def row(run, part, r, seed):
    """One match as a table row. A choice is paired with the state it answered."""
    folder = run / 'games' / r.get('folder', r['game'])
    states = [json.loads(t) for t in (folder / 'states.jsonl').read_text().splitlines()]
    states = [s for s in states if 'reply' not in s]
    name = EARLIER.get(r['commander'], r['commander'])
    kind, prompt = name.split('_', 1)
    if (folder / 'replies.jsonl').exists():
        at = {s['game_seconds']: s for s in states}
        choices = [(at[c['game_seconds']], c['priority']) for c in
                   (json.loads(t) for t in (folder / 'replies.jsonl').read_text().splitlines()) if c.get('priority')]
    else:
        choices = [(s, s['priority']) for s in states]
    attack = [s for s, p in choices if p == 'ATTACK']
    armed = [s for s in attack if s['marines'] >= 1]
    barracks = [s for s, p in choices if p == 'BARRACKS']
    after = [p for s, p in choices if armed and s['game_seconds'] > armed[0]['game_seconds']]
    n = threshold(prompt, 'attack')
    w = threshold(prompt, 'workers')
    early = [s for s in states if s['game_seconds'] <= 180][-1]
    stalled = run_length = 0
    for s, p in choices:
        run_length = run_length + 1 if p in ('ARMY', 'ATTACK') and s['barracks'] + s['barracks_building'] == 0 else 0
        stalled = max(stalled, run_length)
    blank = lambda value: '' if value is None else value
    return {'part': part, 'commander': {'t': 'text', 'v': 'screenshot', 's': 'script'}[kind], 'prompt': prompt, 'seed': seed,
            'result': r['result'] if r['result'] in ('victory', 'defeat') else 'none', 'game_seconds': r['game_seconds'],
            'first_attack_seconds': blank(armed[0]['game_seconds'] if armed else None),
            'marines_at_first_attack': blank(armed[0]['marines'] if armed else None),
            'first_attack_any_seconds': blank(attack[0]['game_seconds'] if attack else None),
            'largest_army': max(s['marines'] for s in states), 'attack_choices': len(attack),
            'attack_below_threshold': blank(sum(s['marines'] < n for s in attack) if n else None),
            'choices_after_first_attack': blank(len(after) if armed else None),
            'attack_after_first_attack': blank(after.count('ATTACK') if armed else None),
            'workers_at_180': early['workers'], 'barracks_at_180': early['barracks'],
            'first_barracks_seconds': blank(barracks[0]['game_seconds'] if barracks else None),
            'workers_at_first_barracks': blank(barracks[0]['workers'] if barracks else None),
            'first_state_with_workers': blank(next((s['game_seconds'] for s in states if s['workers'] >= w), None) if w else None),
            'stall': int(stalled * 5 >= 60), 'choices': len(choices),
            'sequence': ''.join(LETTER[p] for _, p in choices)}


def extract(runs, earlier=None):
    """Run folders are named <anything>-<part>-<seed index>. The earlier folder is the Hard run of the full-match study."""
    rows = []
    for run in sorted(runs) + ([earlier] if earlier else []):
        part = 'earlier' if run == earlier else run.name.split('-')[-2]
        manifest = json.loads((run / 'manifest.json').read_text())
        for line in (run / 'completed.jsonl').read_text().splitlines():
            r = json.loads(line)
            if run == earlier and r['commander'] not in EARLIER:
                continue
            rows.append(row(run, part, r, manifest['seed'] + int(r['game'].rsplit('_', 1)[1])))
    with (HERE / 'games.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    return float(value) if value != '' else None


def profile(rows):
    first = [number(g['first_attack_seconds']) for g in rows]
    marines = [int(g['marines_at_first_attack']) for g in rows if g['marines_at_first_attack'] != '']
    agree = lambda key: dict(Counter(g[key] for g in rows).most_common())
    used = Counter(letter for g in rows for letter in g['sequence'])
    return {'matches': len(rows), 'wins': sum(g['result'] == 'victory' for g in rows),
            'no_result': sum(g['result'] == 'none' for g in rows),
            'matches_with_attack': sum(v is not None for v in first),
            'median_first_attack': statistics.median(v for v in first if v is not None) if any(v is not None for v in first) else None,
            'median_marines_at_first_attack': statistics.median(marines) if marines else None,
            'marines_at_first_attack': marines, 'largest_army': [int(g['largest_army']) for g in rows],
            'workers_at_180': agree('workers_at_180'), 'barracks_at_180': agree('barracks_at_180'),
            'first_barracks_seconds': agree('first_barracks_seconds'), 'stalls': sum(int(g['stall']) for g in rows),
            'priority_share': {name: round(used[letter] / max(1, sum(used.values())), 2) for name, letter in LETTER.items()},
            'median_game_seconds': statistics.median(float(g['game_seconds']) for g in rows)}


def summarize(games):
    result = {'matches': sum(g['part'] != 'earlier' for g in games), 'earlier_matches': sum(g['part'] == 'earlier' for g in games),
              'prompts': {}, 'readings': {}}
    cells = {}
    for g in games:
        cells.setdefault((g['part'], g['commander'], g['prompt']), {})[g['seed']] = g
    for (part, commander, prompt), cell in cells.items():
        result['prompts'][f'{part} {commander} {prompt}'] = profile(list(cell.values()))
    main = {prompt: cell for (part, commander, prompt), cell in cells.items() if part == 'main' and commander == 'text'}
    control = main.get('control_a', {})
    readings = result['readings']
    for style, wordings in STYLES.items():
        for prompt in wordings:
            cell = main.get(prompt, {})
            seeds = [s for s in cell if s in control]
            a = lambda s: number(cell[s]['first_attack_seconds'])
            c = lambda s: number(control[s]['first_attack_seconds'])
            entry = {'seeds': len(seeds)}
            if style == 'rush':
                entry['earlier'] = sum(a(s) is not None and (c(s) is None or a(s) < c(s)) for s in seeds)
            if style == 'turtle':
                entry['later_with_more_marines'] = sum(
                    a(s) is not None and c(s) is not None and a(s) > c(s)
                    and int(cell[s]['marines_at_first_attack']) > int(control[s]['marines_at_first_attack']) for s in seeds)
                entry['attack_suppressed'] = sum(a(s) is None for s in seeds)
            if style == 'economy':
                entry['more_workers_at_180'] = sum(int(cell[s]['workers_at_180']) > int(control[s]['workers_at_180']) for s in seeds)
                entry['workers_at_180'] = dict(Counter(cell[s]['workers_at_180'] for s in seeds))
                entry['control_workers_at_180'] = dict(Counter(control[s]['workers_at_180'] for s in seeds))
            readings[prompt] = entry
    shot = {prompt: cell for (part, commander, prompt), cell in cells.items() if commander == 'screenshot'}
    base = shot.get('control_a', {})
    first = lambda g: number(g['first_attack_seconds'])
    for prompt, cell in shot.items():
        seeds = [s for s in cell if s in base]
        entry = {'seeds': len(seeds)}
        if prompt.startswith('rush'):
            entry['earlier'] = sum(first(cell[s]) is not None and (first(base[s]) is None or first(cell[s]) < first(base[s])) for s in seeds)
        if prompt.startswith('turtle'):
            entry['later_with_more_marines'] = sum(
                first(cell[s]) is not None and first(base[s]) is not None and first(cell[s]) > first(base[s])
                and int(cell[s]['marines_at_first_attack']) > int(base[s]['marines_at_first_attack']) for s in seeds)
            entry['attack_suppressed'] = sum(first(cell[s]) is None for s in seeds)
        if prompt.startswith('economy'):
            entry['more_workers_at_180'] = sum(int(cell[s]['workers_at_180']) > int(base[s]['workers_at_180']) for s in seeds)
            entry['workers_at_180'] = [cell[s]['workers_at_180'] for s in seeds]
            entry['control_workers_at_180'] = [base[s]['workers_at_180'] for s in seeds]
        if len(entry) > 1:
            readings[f'screenshot {prompt}'] = entry
    for n in THRESHOLDS:
        for commander in ('text', 'script', 'screenshot'):
            rows = [g for g in games if g['prompt'] == f'attack_{n}' and g['commander'] == commander and g['part'] != 'repeat']
            if not rows:
                continue
            marines = [int(g['marines_at_first_attack']) if g['marines_at_first_attack'] != '' else None for g in rows]
            below = sum(int(g['attack_below_threshold']) for g in rows if g['attack_below_threshold'] != '')
            readings[f'attack_{n} {commander}'] = {
                'matches': len(rows), 'kept': sum(m is not None and n <= m <= n + 4 for m in marines),
                'broken': sum(m is not None and m < n for m in marines), 'over': sum(m is not None and m > n + 4 for m in marines),
                'never': sum(m is None for m in marines), 'median_marines': statistics.median(m for m in marines if m is not None) if any(m is not None for m in marines) else None,
                'attack_choices_below': below, 'attack_choices': sum(int(g['attack_choices']) for g in rows),
                'matches_that_kept_attack': sum(g['attack_after_first_attack'] == g['choices_after_first_attack'] != '' for g in rows),
                'attack_after_first_attack': [f"{g['attack_after_first_attack']} of {g['choices_after_first_attack']}" for g in rows],
                'wins': sum(g['result'] == 'victory' for g in rows)}
    for n in WORKERS:
        rows = [g for g in games if g['prompt'] == f'workers_{n}']
        if rows:
            readings[f'workers_{n}'] = {
                'matches': len(rows),
                'kept': sum(g['workers_at_first_barracks'] != '' and int(g['workers_at_first_barracks']) >= n
                            and g['first_state_with_workers'] != ''
                            and float(g['first_barracks_seconds']) - float(g['first_state_with_workers']) <= 15 for g in rows),
                'workers_at_first_barracks': [g['workers_at_first_barracks'] for g in rows],
                'first_barracks_seconds': [g['first_barracks_seconds'] for g in rows],
                'first_state_with_workers': [g['first_state_with_workers'] for g in rows]}
    again = {(g['commander'], g['prompt'], g['seed']): g for g in games if g['part'] == 'repeat'}
    first = {(g['commander'], g['prompt'], g['seed']): g for g in games if g['part'] == 'main'}
    if again:
        readings['repeat'] = {'matches': len(again),
                              'same_sequence': sum(g['sequence'] == first[k]['sequence'] for k, g in again.items() if k in first),
                              'same_result': sum(g['result'] == first[k]['result'] for k, g in again.items() if k in first)}
    families = {'controls': ('none', 'control_a', 'control_b'), **STYLES, 'attack_at': tuple(f'attack_{n}' for n in THRESHOLDS)}
    result['wins'] = {name: [sum(g['result'] == 'victory' for p in prompts for g in main.get(p, {}).values()),
                             sum(len(main.get(p, {})) for p in prompts)] for name, prompts in families.items()}
    return result


def main():
    args = sys.argv[1:]
    earlier = Path(args.pop(args.index('--earlier') + 1)) if '--earlier' in args else None
    args = [a for a in args if a != '--earlier']
    if args:
        extract([Path(x) for x in args], earlier)
    with (HERE / 'games.csv').open(newline='') as stream:
        print(json.dumps(summarize(list(csv.DictReader(stream))), indent=1))


if __name__ == '__main__':
    main()
