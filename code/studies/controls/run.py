"""Play the control games for the script and VLM comparison.

Preview:  uv run python studies/controls/run.py --output runs/controls
Play:     add --launch-game --colima-profile sc2-arena --sc2-path /path/to/StarCraftII
"""
import argparse
import csv
import hashlib
import json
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

DELAY = 2.59
PASSES = 3
# Controller name: (arm passed to the runner, script behavior, worker file, passes played).
ARMS = {'none': ('script', 'none', 'live_worker.py', PASSES),
        'script_delay': ('script', 'delay', 'live_worker.py', PASSES),
        'vlm_pursue': ('dense', None, 'pursue_worker.py', PASSES),
        'script': ('script', None, 'live_worker.py', 1),
        'dense': ('dense', None, 'live_worker.py', 1),
        'script_delay_pursue': ('script', 'delay', 'pursue_worker.py', 0)}
# Follow-up games: controller name and passes played.
FOLLOWUP = {'script_delay_pursue': PASSES, 'script_delay': 1, 'vlm_pursue': 1}
# Second follow-up: the script with each order delayed as the matching VLM order was.
# Behavior 'yoke' names the study and controller in orders.csv whose delays are replayed.
ARMS.update(script_yoked=('script', ('yoke', 'repeats', 'dense'), 'live_worker.py', 0),
            script_yoked_pursue=('script', ('yoke', 'controls', 'vlm_pursue'), 'pursue_worker.py', 0))
YOKED = {'script_yoked': PASSES, 'script_yoked_pursue': PASSES, 'dense': 1, 'vlm_pursue': 1}
SEND_SECONDS = 0.1
state = {'active': False, 'sent': set(), 'script': None, 'delays': {}, 'asked': {}}
send = model.local_request
choose = live.baseline_choice


def request(path, payload=None, timeout=60):
    if state['active'] and path == '/api/chat':
        state['sent'].add(hashlib.sha256(payload['messages'][0]['content'].encode()).hexdigest())
    return send(path, payload, timeout)


def script_choice(name, view, *args, **kwargs):
    if state['script'] == 'none':
        return 'CONTINUE'
    if state['script'] == 'delay':
        time.sleep(DELAY)
    if isinstance(state['script'], tuple):
        squad = view['logical_controller_id']
        delays = state['delays'].get(squad) or [DELAY]
        asked = state['asked'].get(squad, 0)
        state['asked'][squad] = asked + 1
        time.sleep(max(0., delays[min(asked, len(delays) - 1)] - SEND_SECONDS))
    return choose(name, view, *args, **kwargs)


model.local_request = request
live.baseline_choice = script_choice


def yoked_delays(behavior, number, context):
    """Return each squad's recorded ask-to-send delays, in order, from the matching VLM game."""
    if not isinstance(behavior, tuple):
        return {}
    delays = {}
    with (HERE / 'orders.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if (row['study'], row['arm'], row['pass'], row['context']) == (*behavior[1:], str(number), context) and row['delay_seconds']:
                delays.setdefault(int(row['squad']), []).append((int(row['order']), float(row['delay_seconds'])))
    return {squad: [d for _, d in sorted(rows)] for squad, rows in delays.items()}


class WorkerFile:
    """Launch the container with a chosen worker file; everything else is the runtime's."""

    def __init__(self, runtime, name):
        self.runtime, self.name = runtime, name

    def __getattr__(self, key):
        return getattr(self.runtime, key)

    def native_command(self, name, source, runs, script, arguments=(), interactive=False):
        return self.runtime.native_command(name, source, runs, '/arena/' + self.name, arguments, interactive)


def schedule(contexts, passes, plays=None):
    plays = plays or {n: a[3] for n, a in ARMS.items()}
    games = []
    for number in range(1, passes + 1):
        names = [n for n, count in plays.items() if number <= count]
        for index, ctx in enumerate(contexts):
            shift = (index + number) % len(names)
            games.append((number, ctx, names[shift:] + names[:shift]))
    return games


def check(run, name, result, prompts):
    """Return the reasons a finished game must not count."""
    env = json.loads((run / 'environment_summary.json').read_text())
    errors = []
    if env['cooperative_outcome'] != result['terminal']:
        errors.append('engine outcome differs from the recorded outcome')
    if env['enemy_action_commands_sent'] != 0:
        errors.append('enemy command sent')
    if ARMS[name][0] == 'script':
        if prompts or result['requests']:
            errors.append('script game called the model')
    else:
        if result['model_errors'] or result['missing_token_rows']:
            errors.append('model reply failed')
        if len(prompts) != 1:
            errors.append('prompt varied or was never sent')
    rows = [json.loads(line) for line in (run / 'responses.jsonl').read_text().splitlines()]
    if name == 'none' and any(r['choice'] != 'CONTINUE' or (r.get('dispatch') or {}).get('owned_command_tags') for r in rows):
        errors.append('no-orders game sent a command')
    if ARMS[name][2] != 'pursue_worker.py' and any((r.get('dispatch') or {}).get('pursuit') for r in rows):
        errors.append('pursuit outside the pursuit controller')
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--setups', type=int, default=24, help='Play only the first N setups')
    p.add_argument('--passes', type=int, default=PASSES)
    p.add_argument('--followup', action='store_true', help='Play the follow-up games')
    p.add_argument('--yoked', action='store_true', help='Play the second follow-up games')
    p.add_argument('--ollama-binary', default='ollama')
    p.add_argument('--launch-game', action='store_true')
    add_runtime_arguments(p)
    a = p.parse_args()
    cfg = json.loads((live.STUDIES / 'realtime/confirmation/plan.json').read_text())
    cfg['model'] = dict(cfg['model'], server_version=None, server_executable_sha256=None)
    plan = schedule(cfg['evaluation'][:a.setups], a.passes, FOLLOWUP if a.followup else YOKED if a.yoked else None)
    total = sum(len(names) for _, _, names in plan)
    if not a.launch_game:
        print(json.dumps({'games': total, 'launch': False}))
        return 0
    runtime = Runtime(a)
    runtime.validate()
    output = a.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'source').mkdir()
    hashes = snapshot_sources(live.ROOT, output / 'source')
    shutil.copy2(HERE / 'pursue_worker.py', output / 'source/pursue_worker.py')
    save(output / 'manifest.json', {
        'created_utc': utc(), 'source_sha256': hashes, 'delay_seconds': DELAY,
        'pursue_worker_sha256': hashlib.sha256((HERE / 'pursue_worker.py').read_bytes()).hexdigest(),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'protocol_sha256': hashlib.sha256((HERE / 'protocol.md').read_bytes()).hexdigest(),
        'followup': a.followup, 'yoked': a.yoked,
        'orders_sha256': hashlib.sha256((HERE / 'orders.csv').read_bytes()).hexdigest(),
        'runtime': runtime.describe(), 'model': cfg['model'], 'games': total})
    started = time.monotonic()
    deadline = started + total * cfg['game_wall_seconds'] + 600
    completed, failures, cleanup, failure, server, server_log = 0, 0, [], None, None, None

    def interrupt(signum, frame):
        raise InterruptedError(f'Signal {signum}')
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        server, server_log = start_model(output, cfg, a.ollama_binary)
        save(output / 'runtime.json', {'image_id': runtime.start(output),
                                       'server_version': model.local_request('/api/version', timeout=5)})
        for number, ctx, names in plan:
            block = []
            for name in names:
                arm, behavior, worker_file, _ = ARMS[name]
                if time.monotonic() + cfg['game_wall_seconds'] > deadline:
                    raise TimeoutError('Campaign limit')
                run = output / 'games' / f'pass_{number}' / ctx['context_id'] / name
                run.mkdir(parents=True)
                label = {'pass': number, 'context': ctx['context_id'], 'arm': name, 'gap': ctx['gap'],
                         'geometry': ctx['geometry_index']}
                append(output / 'attempts.jsonl', dict(label, started=utc()))
                begun = time.monotonic()
                limit = min(deadline, begun + cfg['game_wall_seconds'])
                state.update(sent=set(), script=behavior, asked={},
                             delays=yoked_delays(behavior, number, ctx['context_id']))
                try:
                    with live.worker(WorkerFile(runtime, worker_file), output, run, ctx, limit) as (first, exchange):
                        initial = live.verify_initial(run, ctx, first)
                        spread = max((live.max_displacement(o['canonical'], initial['canonical']) for o in block), default=0.)
                        if spread > cfg['max_initial_displacement']:
                            raise RuntimeError(f'Unmatched initial positions: {spread:.4f} map units')
                        state['active'] = True
                        result = live.play(first, exchange, run, arm, ctx, cfg['model']['seed'], limit)
                    state['active'] = False
                    block.append(initial)
                    errors = check(run, name, result, state['sent'])
                    if errors:
                        raise RuntimeError('; '.join(errors))
                    record = dict(label, **result, wall_seconds=time.monotonic() - begun,
                                  system_prompt_sha256=sorted(state['sent']), displacement=spread)
                    save(run / 'result.json', record)
                    append(output / 'completed.jsonl', record)
                    completed += 1
                    failures = 0
                    print(json.dumps({k: record[k] for k in ('pass', 'context', 'arm', 'won', 'deaths', 'requests')}), flush=True)
                except InterruptedError:
                    raise
                except Exception as exc:
                    failures += 1
                    append(output / 'failed.jsonl', dict(label, error=f'{type(exc).__name__}: {exc}', utc=utc()))
                    print(json.dumps(dict(label, error=str(exc)[:200])), flush=True)
                    if failures >= 3:
                        raise RuntimeError('Three consecutive failed games')
                finally:
                    state['active'] = False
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
