"""Tabulate every order of the repeat and control games, or tally the saved table.

    python3 code/studies/controls/orders.py [REPEATS_RUN CONTROLS_RUN FOLLOWUP_RUN [SECOND_FOLLOWUP_RUN]]
"""
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyze import fate, load  # noqa: E402

FIELDS = ('study', 'pass', 'context', 'arm', 'outcome', 'squad', 'order', 'choice', 'enemy_on_menu', 'script_target', 'fate',
          'target', 'delay_seconds', 'view_age_loops')
KILLS = ('study', 'pass', 'context', 'arm', 'seconds_until_first_enemy_death')
SIGHT = ('pass', 'context', 'gap', 'won', 'seconds_until_no_enemy_visible')
LOOPS_PER_SECOND = 22.4


def menu(folder, row):
    """Read what the model was sent: whether an enemy was on the menu, and the script's target.

    The script's target is the visible enemy with the lowest health. Script games have no saved menu.
    """
    for path in (folder / 'model_requests').glob(f"p{row['player']}_{row['source_loop']}_*.json"):
        request = json.loads(path.read_text())
        if request['request_id'] == row['id']:
            content = request['messages_without_image_bytes'][1]['content']
            enemies = [u for u in json.loads(content)['state']['units'] if u['side'] == 'enemy' and u['health'] > 0]
            lowest = min(enemies, key=lambda u: (u['health'], u['id']))['id'] if enemies else ''
            return int('ATTACK' in content), lowest
    return '', ''


def deaths(folder):
    """Return each enemy name's unit tag per squad, and the confirmed-dead tags by game loop."""
    tags, dead = {}, []
    for line in (folder / 'environment.jsonl').read_text().splitlines():
        e = json.loads(line)
        if e.get('type') == 'state':
            for p in e['players']:
                for u in p['units']:
                    tags[p['logical_controller_id'], u['id']] = u['tag']
        elif e.get('type') == 'visible_native_state':
            dead.append((e['game_loop'], set(e.get('confirmed_dead_enemies') or [])))
    return tags, dead


def orders(study, run):
    rows, kills = [], []
    for path in sorted(run.glob('games/pass_*/*/*/result.json')):
        folder, result = path.parent, json.loads(path.read_text())
        arm = result.get('arm', folder.name)
        if arm == 'none':
            continue
        sent = {}
        for line in (folder / 'rpc.jsonl').read_text().splitlines():
            r = json.loads(line)
            if r.get('op') == 'dispatch_one':
                sent[r['request_id']] = r['sent']
        outcome = 'win' if result['won'] else 'timeout' if result['terminal']['kind'] == 'game_time_limit' else 'defeat'
        tags, dead = deaths(folder)
        first = min((loop for loop, group in dead if group), default=None)
        kills.append({'study': study, 'pass': folder.parents[1].name.split('_')[1], 'context': folder.parent.name, 'arm': arm,
                      'seconds_until_first_enemy_death': '' if first is None else round((first - result['start_loop']) / LOOPS_PER_SECOND, 2)})
        for line in (folder / 'responses.jsonl').read_text().splitlines():
            r = json.loads(line)
            kind = (r['choice'] or '').split('_')[0]
            d = r.get('dispatch') or {}
            target = ''
            if kind == 'ATTACK' and fate(r) in ('attack_held', 'attack_pursued'):
                tag = tags.get((r['player'], r['intent']['actions'][0]['target_id']))
                target = 'dead' if any(tag in group for loop, group in dead if loop <= d['validation_loop']) else 'unseen'
            on_menu, lowest = menu(folder, r) if (folder / 'model_requests').exists() else ('', '')
            same = int(r['choice'] == 'ATTACK_' + lowest) if kind == 'ATTACK' and lowest else ''
            rows.append({'study': study, 'pass': folder.parents[1].name.split('_')[1], 'context': folder.parent.name,
                         'arm': arm, 'outcome': outcome, 'squad': r['player'], 'order': int(r['id'].split('q')[1]),
                         'choice': kind, 'enemy_on_menu': on_menu, 'script_target': same,
                         'fate': fate(r)[7:] if kind == 'ATTACK' else '', 'target': target,
                         'delay_seconds': round(sent[r['id']] - r['issued'], 3) if r['id'] in sent else '',
                         'view_age_loops': d.get('observation_age_at_validation_loops', '')})
    return rows, kills


def sight(run):
    """For each no-orders game, find when the squads first saw no living enemy."""
    rows = []
    for path in sorted(run.glob('games/pass_*/*/none/result.json')):
        result = json.loads(path.read_text())
        first = ''
        for line in (path.parent / 'environment.jsonl').read_text().splitlines():
            s = json.loads(line)
            if s.get('type') == 'state' and not any(u['side'] == 'enemy' and u['health'] > 0 for u in s['players'][0]['units']):
                first = round((s['players'][0]['game_loop'] - result['start_loop']) / LOOPS_PER_SECOND, 2)
                break
        rows.append({'pass': result['pass'], 'context': result['context'], 'gap': result['gap'], 'won': int(result['won']),
                     'seconds_until_no_enemy_visible': first})
    return rows


def write(name, fields, rows):
    with (HERE / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, seen, kills):
    result = {}
    for study, arm in dict.fromkeys((r['study'], r['arm']) for r in rows):
        mine = [r for r in rows if (r['study'], r['arm']) == (study, arm)]
        attacks = [r for r in mine if r['choice'] == 'ATTACK']
        delays = sorted(float(r['delay_seconds']) for r in mine if r['delay_seconds'] != '')
        cut = statistics.quantiles(delays, n=10)
        entry = {'orders': len(mine), 'choices': dict(Counter(r['choice'] for r in mine)),
                 'attack_fates': dict(Counter(r['fate'] for r in attacks)),
                 'delay': {'sent': len(delays), 'median': round(statistics.median(delays), 2),
                           'p10': round(cut[0], 2), 'p90': round(cut[-1], 2)},
                 'choices_by_outcome': {o: dict(Counter(r['choice'] for r in mine if r['outcome'] == o))
                                        for o in ('win', 'timeout', 'defeat')},
                 'late_attack_targets': dict(Counter(r['target'] for r in attacks if r['target']))}
        opening = {}
        for r in mine:
            if r['order'] == '1' and r['delay_seconds'] != '':
                opening.setdefault((r['pass'], r['context']), []).append((float(r['delay_seconds']), r['fate']))
        pairs = [sorted(v) for v in opening.values() if len(v) == 2]
        entry['first_orders'] = {'games': len(pairs),
                                 'earlier_squad_median': round(statistics.median(a[0] for a, b in pairs), 2),
                                 'later_squad_median': round(statistics.median(b[0] for a, b in pairs), 2),
                                 'both_held': sum(a[1] == 'held' and b[1] == 'held' for a, b in pairs)}
        later = [float(r['delay_seconds']) for r in mine if r['order'] != '1' and r['delay_seconds'] != '']
        entry['later_orders_median'] = round(statistics.median(later), 2)
        death = [float(k['seconds_until_first_enemy_death']) for k in kills
                 if (k['study'], k['arm']) == (study, arm) and k['seconds_until_first_enemy_death'] != '']
        entry['first_enemy_death'] = {'games': len(death), 'median_seconds': round(statistics.median(death), 2)}
        if any(r['enemy_on_menu'] != '' for r in mine):
            entry['attacks_on_the_scripts_target'] = [sum(r['script_target'] == '1' for r in attacks), len(attacks)]
            entry['choices_by_enemy_on_menu'] = {flag: dict(Counter(r['choice'] for r in mine if r['enemy_on_menu'] == flag))
                                                 for flag in ('1', '0')}
        games = {}
        for r in mine:
            key = (r['pass'], r['context'])
            games.setdefault(key, [r['outcome'], False])
            games[key][1] |= r['order'] == '1' and r['fate'] == 'held'
        entry['timeouts'] = sum(o == 'timeout' for o, _ in games.values())
        entry['timeouts_with_first_order_held'] = sum(o == 'timeout' and held for o, held in games.values())
        result[f'{study} {arm}'] = entry
    failed = [float(r['seconds_until_no_enemy_visible']) for r in seen if r['won'] == '0' and r['seconds_until_no_enemy_visible'] != '']
    result['no_orders_failures'] = {'games': sum(r['won'] == '0' for r in seen), 'lost_sight_of_every_enemy': len(failed),
                                    'median_seconds': round(statistics.median(failed), 2)}
    return result


def main():
    if len(sys.argv) > 1:
        folders = [Path(x) for x in sys.argv[1:]]
        names = ('repeats', 'controls', 'followup', 'yoked')
        tables = [orders(name, folder) for name, folder in zip(names, folders)]
        write('orders.csv', FIELDS, [r for rows, _ in tables for r in rows])
        write('kills.csv', KILLS, [k for _, kills in tables for k in kills])
        write('sight.csv', SIGHT, sight(folders[1]))
    print(json.dumps(summarize(load(HERE / 'orders.csv'), load(HERE / 'sight.csv'), load(HERE / 'kills.csv')), indent=1))


if __name__ == '__main__':
    main()
