"""Tally the model-input games from the run folder or from the saved table.

    python3 code/studies/inputs/analyze.py [RUN_FOLDER SECOND_MODEL_FOLDER CHECK_FOLDER]
"""
import csv
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('controls_analyze', HERE.parent / 'controls/analyze.py')
controls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controls)
compare, load, sign_test = controls.compare, controls.load, controls.sign_test

KINDS = ('attack', 'move', 'retreat', 'hold', 'continue')
ARMS = ('both', 'text_only', 'image_only', 'second_model', 'both_check', 'text_only_check', 'image_only_check')
FIELDS = ('pass', 'context', 'geometry', 'gap', 'arm', 'won', 'timeout', 'deaths', 'deaths_pair', 'deaths_single',
          'game_loops', 'replies', 'reply_median', *(f's{s}_{k}' for s in (1, 2) for k in KINDS))


def extract(runs):
    games, times = [], []
    for index, run in enumerate(runs):
        for line in (run / 'attempts.jsonl').read_text().splitlines():
            a = json.loads(line)
            folder = run / 'games' / f"pass_{a['pass']}" / a['context'] / a['arm']
            name = (a['arm'], 'second_model', a['arm'] + '_check')[index]
            row = dict.fromkeys(FIELDS, '')
            row.update({k: a[k] for k in ('pass', 'context', 'geometry', 'gap')}, arm=name)
            if (folder / 'result.json').exists():
                r = json.loads((folder / 'result.json').read_text())
                replies = [json.loads(t) for t in (folder / 'responses.jsonl').read_text().splitlines()]
                kinds = Counter((x['player'], (x['choice'] or '').split('_')[0].lower()) for x in replies)
                seconds = sorted(x['http_seconds'] for x in replies if x['http_seconds'] is not None)
                times.extend({'arm': name, 'pass': a['pass'], 'context': a['context'], 'seconds': round(t, 3)} for t in seconds)
                row.update(won=int(r['won']), timeout=int(r['terminal']['kind'] == 'game_time_limit'),
                           deaths=sum(r['deaths']), deaths_pair=r['deaths'][0], deaths_single=r['deaths'][1],
                           game_loops=r['game_loops'], replies=len(replies),
                           reply_median=round(seconds[len(seconds) // 2], 3) if seconds else '',
                           **{f's{s}_{k}': kinds[s, k] for s in (1, 2) for k in KINDS})
            games.append(row)
    for name, rows, fields in (('games.csv', games, FIELDS), ('replies.csv', times, ('arm', 'pass', 'context', 'seconds'))):
        with (HERE / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)


def choices(rows, squads=(1, 2)):
    return {k: sum(int(g[f's{s}_{k}']) for g in rows for s in squads) for k in KINDS}


def layout_compare(a, b, value):
    """Sign test over layouts on a per-layout value of two sets of games."""
    layouts = sorted({g['geometry'] for g in a + b})
    x = {n: value([g for g in a if g['geometry'] == n]) for n in layouts}
    y = {n: value([g for g in b if g['geometry'] == n]) for n in layouts}
    more, fewer = sum(x[n] > y[n] for n in layouts), sum(x[n] < y[n] for n in layouts)
    return {'first_higher': more, 'second_higher': fewer, 'equal': len(layouts) - more - fewer,
            'sign_test_p': round(sign_test(more, fewer), 5)}


def quantile(values, q):
    return round(values[min(len(values) - 1, int(q * len(values)))], 2) if values else None


def summarize(games, times, none):
    done = [g for g in games if g['won'] != '']
    arm = {name: [g for g in done if g['arm'] == name] for name in ARMS}
    result = {'attempted': len(games), 'with_outcome': len(done), 'controllers': {}}
    for name, rows in arm.items():
        seconds = sorted(float(t['seconds']) for t in times if t['arm'] == name)
        result['controllers'][name] = {
            'wins': sum(int(g['won']) for g in rows), 'games': len(rows),
            'timeouts': sum(int(g['timeout']) for g in rows), 'deaths': sum(int(g['deaths']) for g in rows),
            'wins_by_pass': [sum(int(g['won']) for g in rows if g['pass'] == p) for p in ('1', '2', '3')],
            'wins_by_gap': {gap: sum(int(g['won']) for g in rows if g['gap'] == gap) for gap in sorted({g['gap'] for g in rows})},
            'replies': len(seconds), 'reply_seconds': [round(median(seconds), 2) if seconds else None, quantile(seconds, .1), quantile(seconds, .9)],
            'choices': choices(rows)}
    result['by_layout'] = {
        'wins, both vs text_only': compare(arm['both'], arm['text_only']),
        'wins, both vs image_only': compare(arm['both'], arm['image_only']),
        'wins, text_only vs image_only': compare(arm['text_only'], arm['image_only']),
        'wins, image_only vs none': compare(arm['image_only'], none),
        'wins, text_only vs none': compare(arm['text_only'], none),
        'wins, both vs second_model': compare(arm['both'], arm['second_model'])}
    return result


def main():
    if len(sys.argv) > 1:
        extract([Path(x) for x in sys.argv[1:]])
    none = [g for g in load(HERE.parent / 'controls/games.csv') if g['arm'] == 'none' and g['won'] != '']
    print(json.dumps(summarize(load(HERE / 'games.csv'), load(HERE / 'replies.csv'), none), indent=2))


if __name__ == '__main__':
    main()
