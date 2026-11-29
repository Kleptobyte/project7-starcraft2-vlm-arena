"""Tally the trained-policy games from a run folder or from the saved table.

    python3 code/studies/rl/analyze.py [RUN_FOLDER]
"""
import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('controls_analyze', HERE.parent / 'controls/analyze.py')
controls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controls)
compare, load = controls.compare, controls.load

FIELDS = ('phase', 'number', 'context', 'geometry', 'gap', 'arm', 'epsilon', 'won', 'timeout', 'deaths', 'decisions')
BLOCK = 48
ORDER = ('ATTACK_LOW', 'ATTACK_NEAR', 'HOLD', 'CONTINUE', 'MOVE_LEFT', 'MOVE_RIGHT', 'MOVE_UP', 'MOVE_DOWN', 'RETREAT_ALL')


def extract(run):
    games = []
    for line in (run / 'attempts.jsonl').read_text().splitlines():
        a = json.loads(line)
        folder = f"{a['number']:03d}" if a['phase'] == 'train' else f"pass_{a['number']}/{a['arm']}"
        path = run / 'games' / a['phase'] / a['context'] / folder / 'result.json'
        row = dict.fromkeys(FIELDS, '')
        row.update({k: a[k] for k in ('phase', 'number', 'context', 'geometry', 'gap', 'arm', 'epsilon')})
        if path.exists():
            r = json.loads(path.read_text())
            row.update(won=int(r['won']), timeout=int(r['terminal']['kind'] == 'game_time_limit'),
                       deaths=sum(r['deaths']), decisions=r['policy_choices'])
        games.append(row)
    with (HERE / 'games.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(games)
    shutil.copy2(run / 'table.json', HERE / 'table.json')


def total(rows):
    return {'wins': sum(int(g['won']) for g in rows), 'games': len(rows),
            'timeouts': sum(int(g['timeout']) for g in rows), 'deaths': sum(int(g['deaths']) for g in rows)}


def summarize(games, table, script, none):
    done = [g for g in games if g['won'] != '']
    train = [g for g in done if g['phase'] == 'train']
    learned = [g for g in done if g['phase'] == 'evaluate' and g['arm'] == 'learned']
    check = [g for g in done if g['phase'] == 'evaluate' and g['arm'] == 'script']
    attempted = [g for g in games if g['phase'] == 'train']
    return {
        'attempted': len(games), 'with_outcome': len(done),
        'training_blocks': [[sum(int(g['won']) for g in attempted[i:i + BLOCK] if g['won'] != ''),
                             sum(g['won'] != '' for g in attempted[i:i + BLOCK])] for i in range(0, len(attempted), BLOCK)],
        'training': total(train), 'learned': total(learned), 'script_day_check': total(check),
        'learned_wins_by_pass': {p: sum(int(g['won']) for g in learned if g['number'] == p)
                                 for p in sorted({g['number'] for g in learned})},
        'learned_wins_by_gap': {gap: [sum(int(g['won']) for g in learned if g['gap'] == gap), sum(g['gap'] == gap for g in learned)]
                                for gap in sorted({g['gap'] for g in learned})},
        'by_layout': {'learned vs none': compare(learned, none), 'learned vs repeat_script': compare(learned, script)},
        'best_action': {row: max(sorted(values, key=ORDER.index), key=values.get) for row, values in sorted(table.items())}}


def main():
    if len(sys.argv) > 1:
        extract(Path(sys.argv[1]))
    plan = json.loads((HERE.parent / 'realtime/confirmation/plan.json').read_text())
    layout = {c['context_id']: str(c['geometry_index']) for c in plan['evaluation']}
    script = [dict(g, geometry=layout[g['context']]) for g in load(HERE.parent / 'repeats/games.csv')
              if g['arm'] == 'script' and g['won'] != '']
    none = [g for g in load(HERE.parent / 'controls/games.csv') if g['arm'] == 'none' and g['won'] != '']
    table = json.loads((HERE / 'table.json').read_text())
    print(json.dumps(summarize(load(HERE / 'games.csv'), table, script, none), indent=2))


if __name__ == '__main__':
    main()
