"""Train a table policy that can ask the VLM, then evaluate it.

Preview:  uv run python studies/gate/run.py --output runs/gate
Play:     add --launch-game --colima-profile sc2-arena --sc2-path /path/to/StarCraftII
"""
import argparse
import hashlib
import json
import random
import shutil
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from arena import live_budget as live, run_match as model  # noqa: E402
from arena.run_budget import append, save, start_model, terminate_group, utc  # noqa: E402
from arena.runtime import Runtime, add_runtime_arguments, snapshot_sources  # noqa: E402
from studies.controls import run as base  # noqa: E402
from studies.rl import run as rl  # noqa: E402
from studies.rl.learner import ACTIONS, Learner, features, options  # noqa: E402

ASK = 'ASK_VLM'
SEED, SEEDS_PER_LAYOUT, PASSES, STEP = 1730, 20, 3, 0.1
EPSILON = (0.3, 0.05)
WORKER = 'pursue_worker.py'
START_TABLE = HERE.parent / 'rl/table.json'
# Evaluation controllers: name and passes played.
EVALUATE = {'gate': PASSES, 'table': 1, 'script': 1}
state = {'mode': 'script', 'epsilon': 0.0, 'episode': [], 'learner': Learner(), 'rng': random.Random(SEED),
         'run': None, 'model_seed': 1729, 'asks': 0}
script = rl.choose


def pick(learner, view, epsilon, rng, ask):
    """Return the table row, the action and its menu key. The key is None when the action asks the VLM."""
    row, keys = features(view), options(view)
    allowed = [a for a in ACTIONS if a in keys] + ([ASK] if ask else [])
    action = rng.choice(allowed) if rng.random() < epsilon else max(allowed, key=lambda a: learner.value(row, a))
    return row, action, keys.get(action)


def ask_vlm(view):
    """Send the squad's view to the VLM and return the menu key it chose."""
    squad = view['logical_controller_id']
    state['asks'] += 1
    _, raw = model.infer(view, [], state['run'], squad - 1, interface='index', request_id=f"ask_{state['asks']:03d}",
                         model_seed=state['model_seed'], observation_mode='image-and-state', profile='none',
                         realtime=True)
    append(state['run'] / 'asks.jsonl', {'squad': squad, 'source_loop': view['game_loop'], 'error': raw.get('error'),
                                        'choice': raw.get('selected_choice'), 'seconds': raw.get('wall_seconds')})
    return raw.get('selected_choice') or 'CONTINUE'


def choice(name, view, *args, **kwargs):
    if state['mode'] == 'script' or len(live.command_menu(view)) == 1:
        return script(name, view, *args, **kwargs)
    row, action, key = pick(state['learner'], view, state['epsilon'], state['rng'], state['mode'] == 'gate')
    state['episode'].append((row, action))
    return ask_vlm(view) if action == ASK else key


live.baseline_choice = choice


def training_setups(evaluation):
    """Return 20 new setups per layout. None repeats an evaluation setup's health assignment in its layout."""
    rng = random.Random(SEED)
    layouts = {c['geometry_index']: c for c in evaluation}
    held = {(c['geometry_index'], str(rl.health(c['seed']))) for c in evaluation}
    setups = []
    for k in range(SEEDS_PER_LAYOUT):
        for g in sorted(layouts):
            seed = rng.randrange(2 ** 31)
            while (g, str(rl.health(seed))) in held:
                seed = rng.randrange(2 ** 31)
            friendly, enemy = rl.health(seed)
            b = layouts[g]
            setups.append({'geometry_index': g, 'layout': b['layout'], 'swap_sides': b['swap_sides'], 'gap': b['gap'],
                           'health': 'mixed', 'context_id': f'train_{g:02d}_{k:02d}', 'seed': seed,
                           'expected_friendly_hp_by_spawn': friendly, 'expected_enemy_hp_by_spawn': enemy,
                           'controller_order': len(setups) % 2})
    return setups


def epsilon(n, total):
    return EPSILON[0] + (EPSILON[1] - EPSILON[0]) * n / max(1, total - 1)


def schedule(evaluation, train=True):
    """Return (phase, number, setup, controller) for every game in order."""
    games = [('train', n, ctx, 'gate') for n, ctx in enumerate(training_setups(evaluation))] if train else []
    for number in range(1, PASSES + 1):
        names = [n for n, count in EVALUATE.items() if number <= count]
        for index, ctx in enumerate(evaluation):
            shift = index % len(names)
            games.extend(('evaluate', number, ctx, name) for name in names[shift:] + names[:shift])
    return games


def check(run, name, result):
    """Return the reasons a finished game must not count."""
    env = json.loads((run / 'environment_summary.json').read_text())
    errors = []
    if env['cooperative_outcome'] != result['terminal']:
        errors.append('engine outcome differs from the recorded outcome')
    if env['enemy_action_commands_sent'] != 0:
        errors.append('enemy command sent')
    asks = [json.loads(line) for line in (run / 'asks.jsonl').read_text().splitlines()] if (run / 'asks.jsonl').exists() else []
    if name != 'gate' and (asks or base.state['sent']):
        errors.append('game called the model')
    if any(a['error'] for a in asks):
        errors.append('model reply failed')
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--setups', type=int, default=24, help='Use only the first N evaluation setups')
    p.add_argument('--train-games', type=int, help='Stop training after N games')
    p.add_argument('--ollama-binary', default='ollama')
    p.add_argument('--launch-game', action='store_true')
    add_runtime_arguments(p)
    a = p.parse_args()
    cfg = json.loads((live.STUDIES / 'realtime/confirmation/plan.json').read_text())
    cfg['model'] = dict(cfg['model'], server_version=None, server_executable_sha256=None)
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
    hashes = snapshot_sources(live.ROOT, output / 'source')
    shutil.copy2(base.HERE / WORKER, output / 'source' / WORKER)
    start = json.loads(START_TABLE.read_text())
    state.update(learner=Learner(json.loads(json.dumps(start))), model_seed=cfg['model']['seed'])
    fixed = Learner(start)
    save(output / 'manifest.json', {
        'created_utc': utc(), 'source_sha256': hashes,
        'files_sha256': {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ('run.py', 'protocol.md')},
        'start_table_sha256': hashlib.sha256(START_TABLE.read_bytes()).hexdigest(),
        'runtime': runtime.describe(), 'model': cfg['model'], 'games': len(plan), 'training_games': training,
        'seed': SEED, 'step': STEP, 'epsilon': EPSILON})
    started = time.monotonic()
    completed, failures, failure, cleanup, server, server_log = 0, 0, None, [], None, None

    def interrupt(signum, frame):
        raise InterruptedError(f'Signal {signum}')
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        server, server_log = start_model(output, cfg, a.ollama_binary)
        save(output / 'runtime.json', {'image_id': runtime.start(output),
                                       'server_version': model.local_request('/api/version', timeout=5)})
        trained = state['learner']
        for phase, number, ctx, name in plan:
            if phase == 'evaluate' and not (output / 'table.json').exists():
                save(output / 'table.json', trained.table)
            folder = f'{number:03d}' if phase == 'train' else f'pass_{number}/{name}'
            run = output / 'games' / phase / ctx['context_id'] / folder
            run.mkdir(parents=True)
            eps = epsilon(number, training) if phase == 'train' else 0.0
            label = {'phase': phase, 'number': number, 'context': ctx['context_id'], 'arm': name, 'gap': ctx['gap'],
                     'geometry': ctx['geometry_index'], 'epsilon': round(eps, 4)}
            append(output / 'attempts.jsonl', dict(label, started=utc()))
            begun = time.monotonic()
            limit = begun + cfg['game_wall_seconds']
            state.update(mode=name, epsilon=eps, episode=[], run=run, asks=0,
                         learner=fixed if name == 'table' else trained)
            base.state.update(sent=set(), script=None)
            try:
                with live.worker(base.WorkerFile(runtime, WORKER), output, run, ctx, limit) as (first, exchange):
                    live.verify_initial(run, ctx, first)
                    base.state['active'] = True
                    result = live.play(first, exchange, run, 'script', ctx, cfg['model']['seed'], limit)
                base.state['active'] = False
                errors = check(run, name, result)
                if errors:
                    raise RuntimeError('; '.join(errors))
                if phase == 'train':
                    trained.update(state['episode'], float(result['won']), STEP)
                    save(output / 'training_table.json', trained.table)
                record = dict(label, **result, asks=state['asks'], wall_seconds=time.monotonic() - begun)
                save(run / 'result.json', record)
                save(run / 'episode.json', state['episode'])
                append(output / 'completed.jsonl', record)
                completed += 1
                failures = 0
                print(json.dumps({k: record[k] for k in ('phase', 'number', 'context', 'arm', 'won', 'deaths', 'asks')}), flush=True)
            except InterruptedError:
                raise
            except Exception as exc:
                failures += 1
                append(output / 'failed.jsonl', dict(label, error=f'{type(exc).__name__}: {exc}', utc=utc()))
                print(json.dumps(dict(label, error=str(exc)[:200])), flush=True)
                if failures >= 3:
                    raise RuntimeError('Three consecutive failed games')
            finally:
                base.state['active'] = False
    except (Exception, KeyboardInterrupt) as exc:
        failure = f'{type(exc).__name__}: {exc}'
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            terminate_group(server)
        except Exception as exc:
            cleanup.append({'model_server': str(exc)})
        if server_log:
            server_log.close()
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
