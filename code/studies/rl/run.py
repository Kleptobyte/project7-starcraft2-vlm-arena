"""Train the table policy, then evaluate it.

Preview:  uv run python studies/rl/run.py --output runs/rl
Play:     add --launch-game --colima-profile sc2-arena --sc2-path /path/to/StarCraftII
"""
import argparse
import hashlib
import json
import random
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from arena import live_budget as live  # noqa: E402
from arena.run_budget import append, save, utc  # noqa: E402
from arena.runtime import Runtime, add_runtime_arguments, snapshot_sources  # noqa: E402
from learner import Learner  # noqa: E402

SEED, SEEDS_PER_LAYOUT, PASSES, STEP = 1729, 20, 3, 0.1
EPSILON = (0.5, 0.05)
state = {'mode': 'script', 'epsilon': 0.0, 'episode': [], 'learner': Learner(), 'rng': random.Random(SEED)}
choose = live.baseline_choice


def choice(name, view, *args, **kwargs):
    if state['mode'] == 'script' or len(live.command_menu(view)) == 1:
        return choose(name, view, *args, **kwargs)
    row, action, key = state['learner'].choose(view, state['epsilon'], state['rng'])
    state['episode'].append((row, action))
    return key


live.baseline_choice = choice


def health(seed):
    """Starting health by spawn slot for the friendly and the enemy Marines, as the map script assigns it."""
    result = []
    for side in (0, 1):
        life = [45, 30, 15]
        random.Random(seed + side).shuffle(life)
        result.append(life)
    return result


def training_setups(evaluation):
    rng = random.Random(SEED)
    layouts = {c['geometry_index']: c for c in evaluation}
    used = {c['seed'] for c in evaluation}
    setups = []
    for k in range(SEEDS_PER_LAYOUT):
        for g in sorted(layouts):
            seed = rng.randrange(2 ** 31)
            while seed in used:
                seed = rng.randrange(2 ** 31)
            used.add(seed)
            friendly, enemy = health(seed)
            base = layouts[g]
            setups.append({'geometry_index': g, 'layout': base['layout'], 'swap_sides': base['swap_sides'],
                           'gap': base['gap'], 'health': 'mixed', 'context_id': f'train_{g:02d}_{k:02d}', 'seed': seed,
                           'expected_friendly_hp_by_spawn': friendly, 'expected_enemy_hp_by_spawn': enemy,
                           'controller_order': len(setups) % 2})
    return setups


def epsilon(n, total):
    return EPSILON[0] + (EPSILON[1] - EPSILON[0]) * n / max(1, total - 1)


def schedule(evaluation, train=True, passes=PASSES):
    """Return (phase, number, setup, arm) for every game in order."""
    games = [('train', n, ctx, 'learned') for n, ctx in enumerate(training_setups(evaluation))] if train else []
    for number in range(1, passes + 1):
        for index, ctx in enumerate(evaluation):
            arms = ['learned', 'script'] if number == 1 else ['learned']
            games.extend(('evaluate', number, ctx, arm) for arm in (arms if index % 2 == 0 else arms[::-1]))
    return games


def check(run, result):
    """Return the reasons a finished game must not count."""
    env = json.loads((run / 'environment_summary.json').read_text())
    errors = []
    if env['cooperative_outcome'] != result['terminal']:
        errors.append('engine outcome differs from the recorded outcome')
    if env['enemy_action_commands_sent'] != 0:
        errors.append('enemy command sent')
    if result['requests']:
        errors.append('game called the model')
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--setups', type=int, default=24, help='Use only the first N evaluation setups')
    p.add_argument('--train-games', type=int, help='Stop training after N games')
    p.add_argument('--launch-game', action='store_true')
    add_runtime_arguments(p)
    a = p.parse_args()
    cfg = json.loads((live.STUDIES / 'realtime/confirmation/plan.json').read_text())
    plan = schedule(cfg['evaluation'][:a.setups])
    if a.train_games is not None:
        plan = [g for g in plan if g[0] != 'train' or g[1] < a.train_games]
    training = sum(g[0] == 'train' for g in plan)
    if not a.launch_game:
        print(json.dumps({'games': len(plan), 'training': training, 'launch': False}))
        return 0
    runtime = Runtime(a)
    runtime.validate()
    output = a.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'source').mkdir()
    save(output / 'manifest.json', {
        'created_utc': utc(), 'source_sha256': snapshot_sources(live.ROOT, output / 'source'),
        'files_sha256': {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ('run.py', 'learner.py', 'protocol.md')},
        'runtime': runtime.describe(), 'games': len(plan), 'training_games': training,
        'seed': SEED, 'step': STEP, 'epsilon': EPSILON})
    started = time.monotonic()
    completed, failures, failure, cleanup = 0, 0, None, []

    def interrupt(signum, frame):
        raise InterruptedError(f'Signal {signum}')
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        save(output / 'runtime.json', {'image_id': runtime.start(output)})
        for phase, number, ctx, arm in plan:
            if phase == 'evaluate' and not (output / 'table.json').exists():
                save(output / 'table.json', state['learner'].table)
            folder = f'{number:03d}' if phase == 'train' else f'pass_{number}/{arm}'
            run = output / 'games' / phase / ctx['context_id'] / folder
            run.mkdir(parents=True)
            eps = epsilon(number, training) if phase == 'train' else 0.0
            label = {'phase': phase, 'number': number, 'context': ctx['context_id'], 'arm': arm, 'gap': ctx['gap'],
                     'geometry': ctx['geometry_index'], 'epsilon': round(eps, 4)}
            append(output / 'attempts.jsonl', dict(label, started=utc()))
            begun = time.monotonic()
            limit = begun + cfg['game_wall_seconds']
            state.update(mode=arm, epsilon=eps, episode=[])
            try:
                with live.worker(runtime, output, run, ctx, limit) as (first, exchange):
                    live.verify_initial(run, ctx, first)
                    result = live.play(first, exchange, run, 'script', ctx, cfg['model']['seed'], limit)
                errors = check(run, result)
                if errors:
                    raise RuntimeError('; '.join(errors))
                if phase == 'train':
                    state['learner'].update(state['episode'], float(result['won']), STEP)
                    save(output / 'training_table.json', state['learner'].table)
                record = dict(label, **result, wall_seconds=time.monotonic() - begun)
                save(run / 'result.json', record)
                append(output / 'completed.jsonl', record)
                completed += 1
                failures = 0
                print(json.dumps({k: record[k] for k in ('phase', 'number', 'context', 'arm', 'won', 'deaths')}), flush=True)
            except InterruptedError:
                raise
            except Exception as exc:
                failures += 1
                append(output / 'failed.jsonl', dict(label, error=f'{type(exc).__name__}: {exc}', utc=utc()))
                print(json.dumps(dict(label, error=str(exc)[:200])), flush=True)
                if failures >= 3:
                    raise RuntimeError('Three consecutive failed games')
    except (Exception, KeyboardInterrupt) as exc:
        failure = f'{type(exc).__name__}: {exc}'
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        cleanup.extend(runtime.close(output))
        signal.signal(signal.SIGTERM, previous)
        summary = {'status': 'complete' if not failure and not cleanup else 'stopped', 'finished_utc': utc(),
                   'completed': completed, 'failure': failure, 'cleanup_errors': cleanup,
                   'wall_seconds': time.monotonic() - started}
        save(output / 'campaign.json', summary)
        print(json.dumps(summary), flush=True)
    return int(bool(failure or cleanup))


if __name__ == '__main__':
    raise SystemExit(main())
