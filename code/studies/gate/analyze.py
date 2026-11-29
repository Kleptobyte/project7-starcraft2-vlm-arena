"""Tally the gated-policy games from the run folder or from the saved tables.

    python3 code/studies/gate/analyze.py [RUN_FOLDER]
"""
import csv
import importlib.util
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('controls_analyze', HERE.parent / 'controls/analyze.py')
controls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controls)
compare, load = controls.compare, controls.load

ASK = 'ASK_VLM'
ORDER = ('ATTACK_LOW', 'ATTACK_NEAR', 'HOLD', 'CONTINUE', 'MOVE_LEFT', 'MOVE_RIGHT', 'MOVE_UP', 'MOVE_DOWN',
         'RETREAT_ALL', ASK)
FIELDS = ('phase', 'number', 'context', 'geometry', 'gap', 'arm', 'epsilon', 'won', 'timeout', 'deaths', 'choices',
          'asks', 'asks_unseen')
BLOCK = 48


def extract(run):
    games = []
    for line in (run / 'attempts.jsonl').read_text().splitlines():
        a = json.loads(line)
        folder = f"{a['number']:03d}" if a['phase'] == 'train' else f"pass_{a['number']}/{a['arm']}"
        path = run / 'games' / a['phase'] / a['context'] / folder
        row = dict.fromkeys(FIELDS, '')
        row.update({k: a[k] for k in FIELDS[:7]})
        if (path / 'result.json').exists():
            r = json.loads((path / 'result.json').read_text())
            episode = json.loads((path / 'episode.json').read_text())
            row.update(won=int(r['won']), timeout=int(r['terminal']['kind'] == 'game_time_limit'),
                       deaths=sum(r['deaths']), choices=r['policy_choices'], asks=r['asks'],
                       asks_unseen=sum(action == ASK and state.startswith('unseen') for state, action in episode))
        games.append(row)
    with (HERE / 'games.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(games)
    shutil.copy2(run / 'table.json', HERE / 'table.json')


def total(rows):
    return {'wins': sum(int(g['won']) for g in rows), 'games': len(rows),
            'timeouts': sum(int(g['timeout']) for g in rows), 'deaths': sum(int(g['deaths']) for g in rows),
            'choices': sum(int(g['choices']) for g in rows), 'asks': sum(int(g['asks']) for g in rows)}


def best(values, seen):
    allowed = [a for a in ORDER if seen or not a.startswith('ATTACK')]
    return max(allowed, key=lambda a: values.get(a, 0.5))


def summarize(games, table, none, vlm):
    done = [g for g in games if g['won'] != '']
    attempted = [g for g in games if g['phase'] == 'train']
    ev = {name: [g for g in done if g['phase'] == 'evaluate' and g['arm'] == name] for name in ('gate', 'table', 'script')}
    first = [g for g in ev['gate'] if g['number'] == '1']
    blocks = [[g for g in attempted[i:i + BLOCK] if g['won'] != ''] for i in range(0, len(attempted), BLOCK)]
    top = {row: best(values, row.startswith('seen')) for row, values in sorted(table.items())}
    return {
        'attempted': len(games), 'with_outcome': len(done),
        'training_blocks': [{'wins': sum(int(g['won']) for g in b), 'fights': len(b),
                             'asks_per_fight': round(sum(int(g['asks']) for g in b) / max(1, len(b)), 2)} for b in blocks],
        'training': total([g for g in done if g['phase'] == 'train']),
        'gate': total(ev['gate']), 'table_pass': total(ev['table']), 'script_pass': total(ev['script']),
        'gate_first_pass_wins': sum(int(g['won']) for g in first),
        'gate_wins_by_pass': [sum(int(g['won']) for g in ev['gate'] if g['number'] == p) for p in ('1', '2', '3')],
        'gate_asks_with_no_enemy_seen': sum(int(g['asks_unseen']) for g in ev['gate']),
        'gate_wins_by_gap': {gap: [sum(int(g['won']) for g in ev['gate'] if g['gap'] == gap),
                                   sum(g['gap'] == gap for g in ev['gate'])] for gap in sorted({g['gap'] for g in ev['gate']})},
        'by_layout': {'gate vs none': compare(ev['gate'], none), 'gate vs vlm_pursue': compare(ev['gate'], vlm),
                      'gate first pass vs table pass': compare(first, ev['table']),
                      'gate first pass vs script pass': compare(first, ev['script'])},
        'best_action': top, 'rows_where_ask_is_best': sorted(r for r, a in top.items() if a == ASK),
        'ask_values': {row: round(values.get(ASK, 0.5), 2) for row, values in sorted(table.items())}}


def main():
    if len(sys.argv) > 1:
        extract(Path(sys.argv[1]))
    control = load(HERE.parent / 'controls/games.csv')
    none = [g for g in control if g['arm'] == 'none' and g['won'] != '']
    vlm = [g for g in control if g['arm'] == 'vlm_pursue' and g['won'] != '']
    table = json.loads((HERE / 'table.json').read_text())
    print(json.dumps(summarize(load(HERE / 'games.csv'), table, none, vlm), indent=2))


if __name__ == '__main__':
    main()
