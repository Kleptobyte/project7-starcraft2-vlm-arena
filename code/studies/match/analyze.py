"""Tally the full matches from the run folders or from the saved tables.

    python3 code/studies/match/analyze.py [RUN_FOLDER ...]
    python3 code/studies/match/analyze.py --repeat RUN_FOLDER
"""
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
LETTER = {'ECONOMY': 'E', 'BARRACKS': 'B', 'ARMY': 'M', 'ATTACK': 'A'}
FIELDS = ('opponent', 'clock', 'commander', 'match', 'result', 'game_seconds', 'first_attack_seconds',
          'marines_at_first_attack', 'workers', 'marines_lost', 'buildings_lost', 'enemy_units_destroyed',
          'choices', 'median_reply_seconds', 'sequence')


def extract(runs, name='games.csv'):
    rows = []
    for run in runs:
        manifest = json.loads((run / 'manifest.json').read_text())
        for line in (run / 'completed.jsonl').read_text().splitlines():
            r = json.loads(line)
            folder = run / 'games' / r.get('folder', r['game'])
            states = [json.loads(t) for t in (folder / 'states.jsonl').read_text().splitlines()]
            seen = {s['game_seconds']: s for s in states if 'reply' not in s}
            if (folder / 'replies.jsonl').exists():
                choices = [json.loads(t) for t in (folder / 'replies.jsonl').read_text().splitlines()]
            else:
                choices = [s for s in states if 'reply' not in s]
            choices = [c for c in choices if c.get('priority')]
            first = next((c['game_seconds'] for c in choices if c['priority'] == 'ATTACK'), None)
            replies = [c['reply_seconds'] for c in choices if 'reply_seconds' in c]
            rows.append({'opponent': manifest['difficulty'], 'clock': 'running' if manifest['realtime'] else 'paused',
                         'commander': r['commander'], 'match': r['game'].rsplit('_', 1)[1],
                         'result': r['result'] if r['result'] in ('victory', 'defeat') else 'none',
                         'game_seconds': r['game_seconds'], 'first_attack_seconds': '' if first is None else first,
                         'marines_at_first_attack': '' if first is None else seen[first]['marines'],
                         'workers': r['workers'], 'marines_lost': r['lost']['marines'],
                         'buildings_lost': r['lost']['buildings'], 'enemy_units_destroyed': r['enemy_units_destroyed'],
                         'choices': len(choices),
                         'median_reply_seconds': round(statistics.median(replies), 2) if replies else '',
                         'sequence': ''.join(LETTER[c['priority']] for c in choices)})
    with (HERE / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def earlier(a, b):
    """Matches in which a first chose ATTACK before b did. Never choosing ATTACK counts as last."""
    time = lambda g: float(g['first_attack_seconds']) if g['first_attack_seconds'] else float('inf')
    return sum(time(a[m]) < time(b[m]) for m in a if m in b), sum(m in b for m in a)


def summarize(games):
    result = {'matches': len(games), 'cells': {}, 'styles': {}, 'screenshot': {}}
    cells = {}
    for g in games:
        cells.setdefault((g['opponent'], g['clock'], g['commander']), {})[g['match']] = g
    for (opponent, clock, commander), cell in cells.items():
        rows = list(cell.values())
        attacks = [float(g['first_attack_seconds']) for g in rows if g['first_attack_seconds']]
        replies = [float(g['median_reply_seconds']) for g in rows if g['median_reply_seconds']]
        used = Counter(letter for g in rows for letter in g['sequence'])
        result['cells'][f'{opponent} {clock} {commander}'] = {
            'matches': len(rows), **{k: sum(g['result'] == k for g in rows) for k in ('victory', 'defeat', 'none')},
            'median_game_seconds': statistics.median(float(g['game_seconds']) for g in rows),
            'matches_with_attack': len(attacks),
            'median_first_attack_seconds': statistics.median(attacks) if attacks else None,
            'median_marines_at_first_attack': statistics.median(
                int(g['marines_at_first_attack']) for g in rows if g['first_attack_seconds']) if attacks else None,
            'median_workers': statistics.median(int(g['workers']) for g in rows),
            'marines_lost': sum(int(g['marines_lost']) for g in rows),
            'priority_share': {name: round(used[letter] / max(1, sum(used.values())), 2) for name, letter in LETTER.items()},
            'median_reply_seconds': statistics.median(replies) if replies else None}
    for (opponent, clock, commander), cell in cells.items():
        if clock != 'paused':
            continue
        for a, b in (('vlm_rush', 'vlm_turtle'), ('vlm_rush', 'vlm'), ('vlm', 'vlm_turtle'), ('vlm', 'vlm_economy')):
            if commander == a and (opponent, clock, b) in cells:
                first, both = earlier(cell, cells[opponent, clock, b])
                wins = [sum(g['result'] == 'victory' for g in c.values()) for c in (cell, cells[opponent, clock, b])]
                result['styles'][f'{opponent}: {a} before {b}'] = {'attack_earlier': first, 'matches': both, 'wins': wins}
        if commander == 'vlm' and (opponent, clock, 'vlm_text') in cells:
            other = cells[opponent, clock, 'vlm_text']
            both = [m for m in cell if m in other]
            result['screenshot'][opponent] = {
                'matches': len(both), 'same_sequence': sum(cell[m]['sequence'] == other[m]['sequence'] for m in both),
                'same_result': sum(cell[m]['result'] == other[m]['result'] for m in both)}
    return result


def repeats(games, again):
    """Compare a second play of some matches with the counted play of the same commander and seed."""
    key = lambda g: (g['opponent'], g['clock'], g['commander'], g['match'])
    first = {key(g): g for g in games}
    result = {}
    for g in again:
        cell = result.setdefault(g['commander'], {'matches': 0, 'same_sequence': 0, 'same_result': 0, 'wins': 0, 'wins_counted': 0})
        cell['matches'] += 1
        cell['same_sequence'] += g['sequence'] == first[key(g)]['sequence']
        cell['same_result'] += g['result'] == first[key(g)]['result']
        cell['wins'] += g['result'] == 'victory'
        cell['wins_counted'] += first[key(g)]['result'] == 'victory'
    return result


def main():
    if sys.argv[1:2] == ['--repeat']:
        extract([Path(x) for x in sys.argv[2:]], 'repeat.csv')
    elif len(sys.argv) > 1:
        extract([Path(x) for x in sys.argv[1:]])
    with (HERE / 'games.csv').open(newline='') as stream:
        games = list(csv.DictReader(stream))
    result = summarize(games)
    if (HERE / 'repeat.csv').exists():
        with (HERE / 'repeat.csv').open(newline='') as stream:
            result['repeat'] = repeats(games, list(csv.DictReader(stream)))
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
