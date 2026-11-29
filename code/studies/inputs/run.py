"""Play the model-input games: the VLM with the screenshot, the unit list, or both.

Preview:  uv run python studies/inputs/run.py --output runs/inputs
Play:     add --launch-game --colima-profile sc2-arena --sc2-path /path/to/StarCraftII
"""
import argparse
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
from studies.controls import run as base  # noqa: E402

PASSES = 3
WORKER = 'pursue_worker.py'
ARMS = ('both', 'text_only', 'image_only')
state = {'arm': 'both', 'stripped': 0}
infer = model.infer
forward = model.local_request


def without_units(content):
    """Remove the unit lists from a request's user message. The order menu stays."""
    message = json.loads(content)
    message['state']['units'] = []
    message['state'].pop('allied_units', None)
    return json.dumps(message)


def request(path, payload=None, timeout=60):
    if path == '/api/chat' and base.state['active'] and state['arm'] == 'image_only':
        user = payload['messages'][1]
        payload = dict(payload, messages=[payload['messages'][0], dict(user, content=without_units(user['content']))])
        state['stripped'] += 1
    return forward(path, payload, timeout)


def chosen(view, history, run, index, **options):
    """Send the request with the inputs of the current controller."""
    if state['arm'] == 'text_only':
        options['observation_mode'] = 'state-only'
    return infer(view, history, run, index, **options)


model.local_request = request
model.infer = chosen


def schedule(contexts, passes=PASSES, names=None):
    games = []
    names = list(names or ARMS)
    for number in range(1, passes + 1):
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
    if result['model_errors'] or result['missing_token_rows']:
        errors.append('model reply failed')
    if len(prompts) != 1:
        errors.append('prompt varied or was never sent')
    modes = {json.loads(p.read_text())['observation_mode'] for p in (run / 'model_requests').glob('*.json')}
    if modes != {'state-only' if name == 'text_only' else 'image-and-state'}:
        errors.append('wrong inputs sent')
    if (state['stripped'] != result['requests']) if name == 'image_only' else state['stripped']:
        errors.append('unit list removal differs from the controller')
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--setups', type=int, default=24, help='Play only the first N setups')
    p.add_argument('--passes', type=int, default=PASSES)
    p.add_argument('--model', help='Play only the both-inputs controller with this cached model')
    p.add_argument('--ollama-binary', default='ollama')
    p.add_argument('--launch-game', action='store_true')
    add_runtime_arguments(p)
    a = p.parse_args()
    cfg = json.loads((live.STUDIES / 'realtime/confirmation/plan.json').read_text())
    cfg['model'] = dict(cfg['model'], server_version=None, server_executable_sha256=None)
    if a.model:
        cfg['model'] = dict(cfg['model'], name=a.model, digest=None)
    plan = schedule(cfg['evaluation'][:a.setups], a.passes, ('both',) if a.model else None)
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
    shutil.copy2(base.HERE / WORKER, output / 'source' / WORKER)
    save(output / 'manifest.json', {
        'created_utc': utc(), 'source_sha256': hashes,
        'files_sha256': {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ('run.py', 'protocol.md')},
        'pursue_worker_sha256': hashlib.sha256((base.HERE / WORKER).read_bytes()).hexdigest(),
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
            for name in names:
                if time.monotonic() + cfg['game_wall_seconds'] > deadline:
                    raise TimeoutError('Campaign limit')
                run = output / 'games' / f'pass_{number}' / ctx['context_id'] / name
                run.mkdir(parents=True)
                label = {'pass': number, 'context': ctx['context_id'], 'arm': name, 'gap': ctx['gap'],
                         'geometry': ctx['geometry_index']}
                append(output / 'attempts.jsonl', dict(label, started=utc()))
                begun = time.monotonic()
                limit = min(deadline, begun + cfg['game_wall_seconds'])
                state.update(arm=name, stripped=0)
                base.state.update(sent=set(), script=None)
                try:
                    with live.worker(base.WorkerFile(runtime, WORKER), output, run, ctx, limit) as (first, exchange):
                        live.verify_initial(run, ctx, first)
                        base.state['active'] = True
                        result = live.play(first, exchange, run, 'dense', ctx, cfg['model']['seed'], limit)
                    base.state['active'] = False
                    errors = check(run, name, result, base.state['sent'])
                    if errors:
                        raise RuntimeError('; '.join(errors))
                    record = dict(label, **result, wall_seconds=time.monotonic() - begun,
                                  system_prompt_sha256=sorted(base.state['sent']))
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
