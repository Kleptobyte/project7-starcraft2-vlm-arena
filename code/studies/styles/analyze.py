"""Tally the play-style games from the run folder or from the saved table.

    python3 code/studies/styles/analyze.py [RUN_FOLDER]
"""
import csv
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('controls_analyze', HERE.parent / 'controls/analyze.py')
controls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controls)
compare, load, sign_test = controls.compare, controls.load, controls.sign_test

KINDS = ('attack', 'move', 'retreat', 'hold', 'continue')
STYLES = {'none': ('none', 'none'), 'rush': ('rush', 'rush'), 'turtle': ('turtle', 'turtle'),
          'rush_turtle': ('rush', 'turtle'), 'turtle_rush': ('turtle', 'rush')}
FIELDS = ('pass', 'context', 'geometry', 'gap', 'arm', 'won', 'timeout', 'deaths', 'deaths_pair', 'deaths_single',
          'game_loops', *(f's{s}_{k}' for s in (1, 2) for k in KINDS))


def extract(run):
    games = []
    for line in (run / 'attempts.jsonl').read_text().splitlines():
        a = json.loads(line)
        folder = run / 'games' / f"pass_{a['pass']}" / a['context'] / a['arm']
        row = dict.fromkeys(FIELDS, '')
        row.update({k: a[k] for k in ('pass', 'context', 'geometry', 'gap', 'arm')})
        if (folder / 'result.json').exists():
            r = json.loads((folder / 'result.json').read_text())
            replies = [json.loads(t) for t in (folder / 'responses.jsonl').read_text().splitlines()]
            kinds = Counter((x['player'], (x['choice'] or '').split('_')[0].lower()) for x in replies)
            row.update(won=int(r['won']), timeout=int(r['terminal']['kind'] == 'game_time_limit'),
                       deaths=sum(r['deaths']), deaths_pair=r['deaths'][0], deaths_single=r['deaths'][1],
                       game_loops=r['game_loops'], **{f's{s}_{k}': kinds[s, k] for s in (1, 2) for k in KINDS})
        games.append(row)
    menus = Counter()
    for path in sorted(run.glob('games/*/*/*/model_requests/*.json')):
        r = json.loads(path.read_text())
        system, user = (m['content'] for m in r['messages_without_image_bytes'])
        style = 'rush' if 'Advance and engage' in system else 'turtle' if 'Preserve damaged' in system else 'none'
        menu = json.loads(user)['commands']
        enemy = int(any(v['name'].startswith('ATTACK') for v in menu.values()))
        menus[style, enemy, menu[str(r['selected_action_index'])]['name'].split('_')[0]] += 1
    for name, fields, rows in (('games.csv', FIELDS, games), ('menus.csv', ('style', 'enemy_on_menu', 'choice', 'replies'),
                               [dict(style=s, enemy_on_menu=e, choice=c, replies=n) for (s, e, c), n in sorted(menus.items())])):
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


def passive_share(rows):
    c = choices(rows)
    return (c['retreat'] + c['hold']) / max(1, sum(c.values()))


def summarize(games):
    done = [g for g in games if g['won'] != '']
    arm = {name: [g for g in done if g['arm'] == name] for name in STYLES}
    result = {'attempted': len(games), 'with_outcome': len(done), 'controllers': {}, 'style_choices': {}}
    for name, rows in arm.items():
        wins = [g for g in rows if g['won'] == '1']
        result['controllers'][name] = {
            'wins': len(wins), 'games': len(rows), 'timeouts': sum(int(g['timeout']) for g in rows),
            'deaths': sum(int(g['deaths']) for g in rows),
            'deaths_pair_single': [sum(int(g['deaths_pair']) for g in rows), sum(int(g['deaths_single']) for g in rows)],
            'wins_by_pass': [sum(int(g['won']) for g in rows if g['pass'] == p) for p in ('1', '2', '3')],
            'median_seconds_to_win': round(sorted(int(g['game_loops']) for g in wins)[len(wins) // 2] / 22.4, 1) if wins else None,
            'choices': choices(rows), 'choices_pair': choices(rows, (1,)), 'choices_single': choices(rows, (2,))}
    for style in ('none', 'rush', 'turtle'):
        total = Counter()
        for name, (pair, single) in STYLES.items():
            for squad, s in ((1, pair), (2, single)):
                if s == style:
                    total.update(choices(arm[name], (squad,)))
        result['style_choices'][style] = dict(total)
    deaths = lambda rows: sum(int(g['deaths']) for g in rows)
    result['by_layout'] = {
        'passive share, turtle vs rush': layout_compare(arm['turtle'], arm['rush'], passive_share),
        'wins, rush vs turtle': compare(arm['rush'], arm['turtle']),
        'Marines lost, rush vs turtle': layout_compare(arm['rush'], arm['turtle'], deaths),
        'wins, rush vs none': compare(arm['rush'], arm['none']),
        'wins, turtle vs none': compare(arm['turtle'], arm['none']),
        'wins, rush_turtle vs turtle_rush': compare(arm['rush_turtle'], arm['turtle_rush']),
        'wins, rush_turtle vs none': compare(arm['rush_turtle'], arm['none']),
        'wins, turtle_rush vs none': compare(arm['turtle_rush'], arm['none'])}
    return result


def main():
    if len(sys.argv) > 1:
        extract(Path(sys.argv[1]))
    print(json.dumps(summarize(load(HERE / 'games.csv')), indent=2))


if __name__ == '__main__':
    main()
