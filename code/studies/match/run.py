"""Play full matches against the built-in computer player with a commander that sets one priority at a time.

Preview:  uv run python studies/match/run.py --output runs/match
Play:     add --launch-game --colima-profile sc2-arena --sc2-path /path/to/StarCraftII
"""
import argparse
import base64
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from arena import run_match as model  # noqa: E402
from arena.run_budget import append, save, start_model, terminate_group, utc  # noqa: E402
from arena.runtime import Runtime, add_runtime_arguments  # noqa: E402

PRIORITIES = ('ECONOMY', 'BARRACKS', 'ARMY', 'ATTACK')
SYSTEM = '''You command a Terran base in a StarCraft II match against a computer opponent.
The match is won when every enemy building is destroyed and lost when all of yours are.
Every few seconds you set one priority. Code carries it out until your next reply.
ECONOMY: train workers, up to 22. Workers gather minerals.
BARRACKS: build one more Barracks, up to 5. Marines are trained in Barracks.
ARMY: train Marines and keep them at the base to defend it.
ATTACK: train Marines and send every Marine to find and destroy the enemy base.
Supply Depots are built for you.{inputs}
Reply with JSON: {"priority": one of ECONOMY, BARRACKS, ARMY, ATTACK}.'''
STYLES = {'none': '',
          'rush': 'Play a rush: attack as early as you can with a small army.',
          'turtle': 'Play a turtle defense: build a strong economy and a large army at the base before you attack.',
          'economy': 'Put resource gathering first: train a full set of workers before you build an army.'}
INPUTS = {True: ' The screenshot shows your base or your army.\nUse the screenshot and the state.', False: '\nUse the state.'}
# Commander name: (kind, style). The text commander gets the state line and no screenshot.
# For a script, the second entry is None or the Marine count from which it attacks.
COMMANDERS = {'script': ('script', None), 'random': ('random', None),
              'vlm': ('vlm', 'none'), 'vlm_rush': ('vlm', 'rush'), 'vlm_turtle': ('vlm', 'turtle'),
              'vlm_economy': ('vlm', 'economy'), 'vlm_text': ('text', 'none')}
SCHEMA = {'type': 'object', 'properties': {'priority': {'type': 'string', 'enum': list(PRIORITIES)}},
          'required': ['priority'], 'additionalProperties': False}
STATE = ('game_seconds', 'minerals', 'supply_used', 'supply_cap', 'workers', 'marines', 'barracks', 'barracks_building',
         'depots', 'enemies_visible', 'enemies_near_base', 'enemy_units_destroyed', 'lost', 'priority')


def ask(state, style, folder, options, screenshot=True):
    text = 'State: ' + json.dumps({k: state[k] for k in STATE})
    user = {'role': 'user', 'content': text}
    if screenshot:
        user['images'] = [base64.b64encode((folder / state['frame']).read_bytes()).decode()]
    system = SYSTEM.replace('{inputs}', INPUTS[screenshot]) + ('\n' + STYLES[style] if STYLES[style] else '')
    payload = {'model': model.MODEL, 'stream': False, 'think': False, 'format': SCHEMA, 'keep_alive': '30m',
               'messages': [{'role': 'system', 'content': system}, user], 'options': options}
    started = time.monotonic()
    reply = model.local_request('/api/chat', payload, timeout=120)
    choice = json.loads(reply['message']['content'])['priority']
    return choice, time.monotonic() - started, system, text


def play(runtime, output, name, game, a, options, folder_name=None):
    kind, style = COMMANDERS[name]
    folder_name = folder_name or game
    folder = output / 'games' / folder_name
    arguments = ['--output', f'/runs/games/{folder_name}', '--seed', str(a.seed + int(game.split('_')[-1])), '--map', a.map,
                 '--difficulty', a.difficulty, '--game-minutes', str(a.game_minutes),
                 '--decision-seconds', str(a.decision_seconds),
                 '--commander', 'script' if kind == 'script' else 'stdin'] + (['--realtime'] if a.realtime else []) + (['--clip'] if a.clip else [])
    if kind == 'script':
        arguments += ['--frames'] + (['--attack-at', str(style)] if style is not None else [])
    container = f'sc2-match-{folder_name.replace("_", "-")}'
    command = runtime.native_command(container, HERE, output, '/arena/worker.py', arguments, interactive=True)
    (output / 'games').mkdir(exist_ok=True)
    rng = random.Random(a.seed + int(game.split('_')[-1]))
    with (output / f'{folder_name}.log').open('w') as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                                   env=runtime.environment)
        result, errors = None, 0
        # A match that outlasts the wall limit is stopped and counts as a fault.
        limit = threading.Timer(a.wall_minutes * 60, lambda: subprocess.run(
            runtime.docker + ['rm', '--force', container], env=runtime.environment, capture_output=True))
        limit.start()
        try:
            for line in process.stdout:
                if not line.startswith('ARENA_JSON '):
                    continue
                state = json.loads(line[11:])
                if state['type'] == 'result':
                    result = state
                    break
                row = {'game_seconds': state['game_seconds'], 'frame': state['frame']}
                try:
                    if kind == 'random':
                        row['priority'] = rng.choice(PRIORITIES)
                    else:
                        row['priority'], row['reply_seconds'], system, text = ask(state, style, folder, options, kind == 'vlm')
                        if not (folder / 'system_prompt.txt').exists():
                            (folder / 'system_prompt.txt').write_text(system + '\n')
                        row['state_text'] = text
                    errors = 0
                except Exception as exc:
                    errors += 1
                    row.update(priority=None, error=f'{type(exc).__name__}: {exc}')
                    if errors >= 3:
                        raise RuntimeError('Three failed replies in a row')
                append(folder / 'replies.jsonl', row)
                try:
                    process.stdin.write(json.dumps({'priority': row['priority']}) + '\n')
                    process.stdin.flush()
                except BrokenPipeError:
                    pass  # The match ended while the reply was on its way; the result line follows.
        finally:
            limit.cancel()
            if process.poll() is None:
                try:
                    process.stdin.close()
                    process.wait(timeout=30)
                except Exception:
                    process.kill()
                    subprocess.run(runtime.docker + ['rm', '--force', container],
                                   env=runtime.environment, capture_output=True)
    if result is None:
        raise RuntimeError('Match ended without a result')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--commanders', nargs='+', default=list(COMMANDERS), choices=list(COMMANDERS))
    p.add_argument('--games', type=int, default=5, help='Matches per commander; match i uses the same seed for every commander')
    p.add_argument('--first', type=int, default=0, help='Index of the first match')
    p.add_argument('--map', default='Simple64')
    p.add_argument('--difficulty', default='easy')
    p.add_argument('--realtime', action='store_true')
    p.add_argument('--clip', action='store_true', help='Save a frame after every game step for a clip')
    p.add_argument('--decision-seconds', type=float, default=5)
    p.add_argument('--game-minutes', type=float, default=25)
    p.add_argument('--seed', type=int, default=100)
    p.add_argument('--wall-minutes', type=float, default=40, help='Wall-clock limit for one match')
    p.add_argument('--ollama-binary', default='ollama')
    p.add_argument('--launch-game', action='store_true')
    add_runtime_arguments(p)
    a = p.parse_args()
    # Commanders rotate within each round so that none always plays first.
    plan = [(name, f'{name}_{i}') for i in range(a.first, a.first + a.games) for name in a.commanders[i % len(a.commanders):] + a.commanders[:i % len(a.commanders)]]
    if not a.launch_game:
        print(json.dumps({'games': len(plan), 'commanders': a.commanders, 'launch': False}))
        return 0
    cfg = json.loads((HERE.parent / 'realtime/confirmation/plan.json').read_text())
    cfg['model'] = dict(cfg['model'], server_version=None, server_executable_sha256=None)
    options = {k: cfg['model'][k] for k in ('temperature', 'seed', 'num_predict', 'num_ctx', 'num_thread')}
    runtime = Runtime(a)
    runtime.validate()
    output = a.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'manifest.json', {'created_utc': utc(), 'plan': plan, 'map': a.map, 'difficulty': a.difficulty,
                                    'realtime': a.realtime, 'decision_seconds': a.decision_seconds,
                                    'game_minutes': a.game_minutes, 'seed': a.seed, 'model': cfg['model'],
                                    'system_prompt': SYSTEM, 'styles': STYLES})
    server = server_log = failure = None
    try:
        if any(COMMANDERS[name][0] in ('vlm', 'text') for name, _ in plan):
            server, server_log = start_model(output, cfg, a.ollama_binary)
            model.local_request('/api/generate', {'model': model.MODEL, 'prompt': '', 'stream': False, 'keep_alive': '30m'}, 120)
        runtime.start(output)
        failed = 0
        for name, game in plan:
            if failed >= 2:
                raise RuntimeError('Two matches in a row failed twice')
            failed += 1
            # A match that stops on a fault is replayed once with the same seed.
            for folder_name in (game, game + '_replay'):
                started = time.monotonic()
                try:
                    result = play(runtime, output, name, game, a, options, folder_name)
                    record = dict(result, commander=name, game=game, folder=folder_name,
                                  wall_seconds=round(time.monotonic() - started, 1))
                    append(output / 'completed.jsonl', record)
                    print(json.dumps({k: record[k] for k in ('game', 'result', 'game_seconds', 'marines', 'workers')}), flush=True)
                    failed = 0
                    break
                except Exception as exc:
                    append(output / 'failed.jsonl', {'game': game, 'folder': folder_name, 'error': f'{type(exc).__name__}: {exc}', 'utc': utc()})
                    print(json.dumps({'game': game, 'error': str(exc)[:200]}), flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        failure = f'{type(exc).__name__}: {exc}'
    finally:
        if server:
            terminate_group(server)
        if server_log:
            server_log.close()
        cleanup = runtime.close(output)
        save(output / 'campaign.json', {'finished_utc': utc(), 'failure': failure, 'cleanup_errors': cleanup})
        print(json.dumps({'failure': failure, 'cleanup_errors': cleanup}), flush=True)
    return int(bool(failure or cleanup))


if __name__ == '__main__':
    raise SystemExit(main())
