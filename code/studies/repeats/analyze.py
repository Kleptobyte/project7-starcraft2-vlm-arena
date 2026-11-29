"""Tally the repeat games from a run folder or from the saved table.

    python3 code/studies/repeats/analyze.py [RUN_FOLDER]
"""
import csv
import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ('script', 'dense')
FIELDS = ('pass', 'context', 'gap', 'arm', 'won', 'timeout', 'deaths', 'requests', 'attack', 'move', 'continue', 'game_loops')


def extract(run):
    games = []
    for line in (run / 'attempts.jsonl').read_text().splitlines():
        a = json.loads(line)
        folder = run / 'games' / f"pass_{a['pass']}" / a['context'] / a['arm']
        row = dict.fromkeys(FIELDS, '')
        row.update({k: a[k] for k in ('pass', 'context', 'gap', 'arm')})
        if (folder / 'result.json').exists():
            r = json.loads((folder / 'result.json').read_text())
            kinds = Counter((json.loads(t)['choice'] or '').split('_')[0]
                            for t in (folder / 'responses.jsonl').read_text().splitlines())
            row.update(won=int(r['won']), timeout=int(r['terminal']['kind'] == 'game_time_limit'),
                       deaths=sum(r['deaths']), requests=r['requests'], attack=kinds['ATTACK'], move=kinds['MOVE'],
                       game_loops=r['game_loops'], **{'continue': kinds['CONTINUE']})
        games.append(row)
    with (HERE / 'games.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(games)


def sign_test(more, fewer):
    """Exact two-sided sign test for counts of setups favoring each side."""
    n = more + fewer
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(more, fewer) + 1)) / 2 ** n)


def summarize(games):
    done = {(g['pass'], g['context'], g['arm']): g for g in games if g['won'] != ''}
    passes = sorted({g['pass'] for g in games})
    contexts = sorted({g['context'] for g in games})
    paired = [(p, c) for p in passes for c in contexts if all((p, c, a) in done for a in ARMS)]
    result = {'attempted': len(games), 'with_outcome': len(done), 'complete_pairs': len(paired), 'methods': {}}
    for a in ARMS:
        per_pass = {p: [sum(int(done[p, c, a]['won']) for q, c in paired if q == p), sum(q == p for q, _ in paired)] for p in passes}
        rows = [done[p, c, a] for p, c in paired]
        full = [c for c in contexts if all((p, c, a) in done for p in passes)]
        mixed = sum(len({done[p, c, a]['won'] for p in passes}) > 1 for c in full)
        result['methods'][a] = {'wins_by_pass': per_pass, 'wins': sum(int(r['won']) for r in rows), 'games': len(rows),
                                'timeouts': sum(int(r['timeout']) for r in rows), 'deaths': sum(int(r['deaths']) for r in rows),
                                'setups_with_all_passes': len(full), 'setups_with_mixed_outcomes': mixed}
    wins = {c: [sum(int(done[p, c, a]['won']) for p, x in paired if x == c) for a in ARMS] for c in contexts}
    more = sum(s > v for s, v in wins.values())
    fewer = sum(s < v for s, v in wins.values())
    result['by_setup'] = {'script_won_more': more, 'vlm_won_more': fewer, 'equal': len(wins) - more - fewer,
                          'sign_test_p': round(sign_test(more, fewer), 5)}
    return result


def main():
    if len(sys.argv) > 1:
        extract(Path(sys.argv[1]))
    with (HERE / 'games.csv').open(newline='') as stream:
        print(json.dumps(summarize(list(csv.DictReader(stream))), indent=2))


if __name__ == '__main__':
    main()
