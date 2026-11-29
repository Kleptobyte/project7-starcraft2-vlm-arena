"""Tally the opposing-agents games from the run folder or from the saved table.

    python3 code/studies/opposing/analyze.py [RUN_FOLDER]
"""
import csv
import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = ('attack', 'move', 'retreat', 'hold', 'continue')
FIELDS = ('setup', 'geometry', 'layout', 'swap', 'gap', 'seed', 'order', 'p1_style', 'p2_style', 'winner', 'kind',
          'p1_alive', 'p2_alive', 'game_loop', *(f'p{p}_{k}' for p in (1, 2) for k in KINDS))


def extract(run):
    done = {}
    if (run / 'completed.jsonl').exists():
        for line in (run / 'completed.jsonl').read_text().splitlines():
            r = json.loads(line)
            done[r['setup'], r['p1_style'], r['p2_style']] = r
    games = []
    for line in (run / 'attempts.jsonl').read_text().splitlines():
        a = json.loads(line)
        row = dict.fromkeys(FIELDS, '')
        row.update({k: a[k] for k in FIELDS[:9]})
        r = done.get((a['setup'], a['p1_style'], a['p2_style']))
        if r:
            replies = [json.loads(t) for t in (Path(r['folder']) / 'decisions.jsonl').read_text().splitlines()]
            kinds = Counter((x['player_id'], (x.get('selected_choice') or '').split('_')[0].lower()) for x in replies)
            row.update(winner=r['winner'] or 0, kind=r['kind'], p1_alive=r['alive'][0], p2_alive=r['alive'][1],
                       game_loop=r['game_loop'], **{f'p{p}_{k}': kinds[p, k] for p in (1, 2) for k in KINDS})
        games.append(row)
    with (HERE / 'games.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(games)


def load(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def sign_test(more, fewer):
    n = more + fewer
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(more, fewer) + 1)) / 2 ** n)


def layout_test(rows, first, second):
    """Sign test over layouts on how many games each of two outcomes took."""
    layouts = sorted({g['geometry'] for g in rows})
    a = Counter(g['geometry'] for g in rows if first(g))
    b = Counter(g['geometry'] for g in rows if second(g))
    more, fewer = sum(a[n] > b[n] for n in layouts), sum(a[n] < b[n] for n in layouts)
    return {'first_ahead': more, 'second_ahead': fewer, 'equal': len(layouts) - more - fewer,
            'sign_test_p': round(sign_test(more, fewer), 5)}


def style_of_winner(g):
    return {'1': g['p1_style'], '2': g['p2_style']}.get(g['winner'])


def summarize(games):
    done = [g for g in games if g['winner'] != '']
    mixed = [g for g in done if g['p1_style'] != g['p2_style']]
    result = {'attempted': len(games), 'with_outcome': len(done),
              'mixed': {'games': len(mixed), 'rush_wins': sum(style_of_winner(g) == 'rush' for g in mixed),
                        'turtle_wins': sum(style_of_winner(g) == 'turtle' for g in mixed),
                        'no_winner': sum(g['winner'] == '0' for g in mixed),
                        'rush_wins_as_player': [sum(g['winner'] == p and g[f'p{p}_style'] == 'rush' for g in mixed) for p in '12'],
                        'by_gap': {gap: [sum(style_of_winner(g) == s for g in mixed if g['gap'] == gap) for s in ('rush', 'turtle')]
                                   for gap in sorted({g['gap'] for g in mixed}, key=int)},
                        'by_layout': layout_test(mixed, lambda g: style_of_winner(g) == 'rush',
                                                 lambda g: style_of_winner(g) == 'turtle')},
              'same': {}, 'style_choices': {}, 'alive_at_end': {}}
    for style in ('rush', 'turtle'):
        rows = [g for g in done if g['p1_style'] == g['p2_style'] == style]
        result['same'][style] = {'games': len(rows), 'player_1_wins': sum(g['winner'] == '1' for g in rows),
                                 'player_2_wins': sum(g['winner'] == '2' for g in rows),
                                 'no_winner': sum(g['winner'] == '0' for g in rows)}
        total, alive = Counter(), []
        for g in done:
            for p in '12':
                if g[f'p{p}_style'] == style:
                    total.update({k: int(g[f'p{p}_{k}']) for k in KINDS})
                    alive.append(int(g[f'p{p}_alive']))
        result['style_choices'][style] = dict(total)
        result['alive_at_end'][style] = round(sum(alive) / max(1, len(alive)), 2)
    same = [g for g in done if g['p1_style'] == g['p2_style']]
    result['same']['sides_by_layout'] = layout_test(same, lambda g: g['winner'] == '1', lambda g: g['winner'] == '2')
    return result


def main():
    if len(sys.argv) > 1:
        extract(Path(sys.argv[1]))
    print(json.dumps(summarize(load(HERE / 'games.csv')), indent=2))


if __name__ == '__main__':
    main()
