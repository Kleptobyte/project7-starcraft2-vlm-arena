"""Play the 24 realtime-study setups three times with the attack script and the VLM.

Preview:  uv run python studies/repeats/run.py --output runs/repeats
Play:     add --launch-game --colima-profile sc2-arena --sc2-path /path/to/StarCraftII
"""
import argparse
import hashlib
import json
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from arena import live_budget as live, run_match as model  # noqa: E402
from arena.run_budget import append, save, start_model, terminate_group, utc  # noqa: E402
from arena.runtime import Runtime, add_runtime_arguments, snapshot_sources  # noqa: E402

ARMS = ('script', 'dense')
PASSES = 3
state = {'active': False, 'sent': set()}
send = model.local_request


def request(path, payload=None, timeout=60):
    if state['active'] and path == '/api/chat':
        state['sent'].add(hashlib.sha256(payload['messages'][0]['content'].encode()).hexdigest())
    return send(path, payload, timeout)


model.local_request = request


def check(run, arm, result, prompts):
    """Return the reasons a finished game must not count."""
    env = json.loads((run / 'environment_summary.json').read_text())
    errors = []
    if env['cooperative_outcome'] != result['terminal']:
        errors.append('engine outcome differs from the recorded outcome')
    if env['enemy_action_commands_sent'] != 0:
        errors.append('enemy command sent')
    if arm == 'script':
        if prompts or result['requests']:
            errors.append('script game called the model')
    else:
        if result['model_errors'] or result['missing_token_rows']:
            errors.append('model reply failed')
        if len(prompts) != 1:
            errors.append('prompt varied or was never sent')
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--setups', type=int, default=24, help='Play only the first N setups')
    p.add_argument('--passes', type=int, default=PASSES)
    p.add_argument('--ollama-binary', default='ollama')
    p.add_argument('--launch-game', action='store_true')
    add_runtime_arguments(p)
    a = p.parse_args()
    cfg = json.loads((live.STUDIES / 'realtime/confirmation/plan.json').read_text())
    cfg['model'] = dict(cfg['model'], server_version=None, server_executable_sha256=None)
    contexts = cfg['evaluation'][:a.setups]
    total = len(ARMS) * a.passes * len(contexts)
    if not a.launch_game:
        print(json.dumps({'games': total, 'launch': False}))
        return 0
    runtime = Runtime(a)
    runtime.validate()
    output = a.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'source').mkdir()
    save(output / 'manifest.json', {
        'created_utc': utc(), 'source_sha256': snapshot_sources(live.ROOT, output / 'source'),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'protocol_sha256': hashlib.sha256((HERE / 'protocol.md').read_bytes()).hexdigest(),
        'runtime': runtime.describe(), 'model': cfg['model'], 'setups': len(contexts), 'passes': a.passes})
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
        for number in range(1, a.passes + 1):
            for index, ctx in enumerate(contexts):
                block = []
                for arm in (ARMS if (index + number) % 2 == 0 else ARMS[::-1]):
                    if time.monotonic() + cfg['game_wall_seconds'] > deadline:
                        raise TimeoutError('Campaign limit')
                    run = output / 'games' / f'pass_{number}' / ctx['context_id'] / arm
                    run.mkdir(parents=True)
                    label = {'pass': number, 'context': ctx['context_id'], 'arm': arm, 'gap': ctx['gap']}
                    append(output / 'attempts.jsonl', dict(label, started=utc()))
                    begun = time.monotonic()
                    limit = min(deadline, begun + cfg['game_wall_seconds'])
                    state['sent'] = set()
                    try:
                        with live.worker(runtime, output, run, ctx, limit) as (first, exchange):
                            initial = live.verify_initial(run, ctx, first)
                            spread = max((live.max_displacement(o['canonical'], initial['canonical']) for o in block), default=0.)
                            if spread > cfg['max_initial_displacement']:
                                raise RuntimeError(f'Unmatched initial positions: {spread:.4f} map units')
                            state['active'] = True
                            result = live.play(first, exchange, run, arm, ctx, cfg['model']['seed'], limit)
                        state['active'] = False
                        block.append(initial)
                        errors = check(run, arm, result, state['sent'])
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
