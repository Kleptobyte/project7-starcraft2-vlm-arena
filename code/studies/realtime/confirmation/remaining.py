"""Run only unplayed entries from the locked schedule after the recorded roster interruption."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from arena import live_budget as live
from arena.live_qualification import digest, inherited

ROSTER_ERROR = 'Unexpected non-roster unit entered the bounded cooperative scenario'


def read(path):
    return json.loads(path.read_text())


def remaining(first, cfg):
    manifest = read(first / 'manifest.json')
    stopped = read(first / 'campaign.json')
    attempts = live.rows(first / 'attempts.jsonl')
    planned = [(c, a) for c in cfg['evaluation'] for a in c['arm_order']]
    if (stopped['status'] != 'stopped' or stopped['cleanup_errors']
            or ROSTER_ERROR not in stopped['failure'] or not stopped['owned_server_stopped']
            or not stopped['vm_stopped_by_runner'] or len(attempts) != 43 or stopped['completed'] != 42):
        raise ValueError('Expected the saved roster interruption at attempt 43')
    if (digest(first / 'plan.json') != read(HERE / 'lock.json')['plan_sha256']
            or [(r['context'], r['arm']) for r in attempts] != [(c['context_id'], a) for c, a in planned[:43]]
            or any(digest(first / 'source' / n) != h or digest(live.ROOT / n) != h
                   for n, h in manifest['source_sha256'].items())):
        raise ValueError('Earlier attempt order, plan or gameplay source differs')
    return planned[43:]


def attempt(runtime, out, run, cfg, ctx, arm, previous, deadline):
    start = time.monotonic()
    with live.worker(runtime, out, run, ctx, min(deadline, start + cfg['game_wall_seconds'])) as (state, exchange):
        initial = live.verify_initial(run, ctx, state)
        spread = max((live.max_displacement(p['canonical'], initial['canonical']) for p in previous), default=0)
        if spread > cfg['max_initial_displacement']:
            raise ValueError('Initial positions differ')
        result = live.play(state, exchange, run, arm, ctx, cfg['model']['seed'],
                           min(deadline, start + cfg['game_wall_seconds']))
    native = read(run / 'environment_summary.json')
    if native['cooperative_outcome'] != result['terminal'] or native['enemy_action_commands_sent']:
        raise ValueError('Native close differs from the final observation')
    moving = live.inside_request(run)
    if arm != 'script' and (result['model_errors'] or result['missing_token_rows'] or not moving):
        raise ValueError('Incomplete native model telemetry')
    orders = [r.get('dispatch') or {} for r in live.rows(run / 'responses.jsonl')]
    return dict(result, phase='evaluation', context=ctx['context_id'], arm=arm, wall_seconds=time.monotonic()-start,
                fingerprint=initial['fingerprint'], max_displacement_from_previous_arms=spread,
                observed_in_flight=moving, accepted_intent=sum(bool(d.get('native_fully_accepted')) and
                not d.get('validation_error') and d.get('origin') in ('ollama','focus_fire') for d in orders))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('first', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--launch-game', action='store_true')
    args = p.parse_args()
    first = args.first.resolve()
    cfg = read(HERE / 'plan.json')
    jobs = remaining(first, cfg)
    if not args.launch_game:
        print(f'{len(jobs)} unplayed games.'); return 0
    manifest = read(first / 'manifest.json')
    started = datetime.fromisoformat(manifest['created_utc'])
    deadline = time.monotonic() + cfg['campaign_wall_seconds'] - (datetime.now(timezone.utc)-started).total_seconds()
    if deadline - time.monotonic() < cfg['game_wall_seconds']:
        raise TimeoutError('Original campaign deadline')
    out = args.output.resolve()
    if out != first.parent / 'remainder':
        raise ValueError('The original archive has one continuation directory named remainder')
    out.mkdir(parents=True, exist_ok=False)
    runtime = live.Runtime(argparse.Namespace(**manifest['runtime'], keep_vm=False))
    runtime.validate()
    shutil.copytree(first / 'source', out / 'source')
    for n in ('plan.json','protocol.md'):
        shutil.copy2(first / n, out / n)
    clock = live.clock_evidence(HERE.parent / 'initial/clock.json')
    q = inherited(live.STUDIES, live.ROOT, runtime.game, manifest['expected_image_id'], clock, out)
    live.save(out / 'qualification.json', dict(q, utc=live.utc()))
    live.save(out / 'manifest.json', dict(manifest, created_utc=live.utc(), original_manifest_sha256=digest(first/'manifest.json'),
                                         remaining_runner_sha256=digest(Path(__file__)), interruption_rule_sha256=digest(HERE/'interruption.md')))
    server = log = None
    errors = []
    failure = None
    def interrupted(signum, frame):
        raise InterruptedError(f'Signal {signum}')
    prior = signal.signal(signal.SIGTERM, interrupted)
    def resources():
        snap = live.checks.resource_snapshot(out, owned_pids=() if server is None else (server.pid,))
        live.append(out/'resources.jsonl', snap)
        guard = live.checks.resource_guard(snap, min_disk_free_gib=8)
        if not guard['ok']:
            raise RuntimeError(str(guard['errors']))
    try:
        resources()
        server, log = live.start_model(out, cfg, manifest['model_binary'])
        image = runtime.start(out)
        live.save(out/'runtime.json', dict(image_id=image, initial_vm_status=runtime.initial_vm_status, vm_started=runtime.vm_started))
        if image != manifest['expected_image_id']:
            raise ValueError('Wrong native image')
        for ctx, arm in jobs:
            if time.monotonic() + cfg['game_wall_seconds'] > deadline:
                raise TimeoutError('Original campaign deadline')
            resources()
            name = ctx['context_id']
            previous = [read(f) for base in (first, out)
                        for f in (base/'evaluation'/name).glob('*/initial.json')]
            run = out/'evaluation'/name/arm
            run.mkdir(parents=True, exist_ok=False)
            label = dict(phase='evaluation', context=name, arm=arm)
            live.append(out/'attempts.jsonl', dict(label, started=live.utc()))
            try:
                result = attempt(runtime, out, run, cfg, ctx, arm, previous, deadline)
            except RuntimeError as exc:
                if ROSTER_ERROR not in str(exc) or read(run/'cleanup.json')['errors']:
                    raise
                live.append(out/'interrupted.jsonl', dict(label, reason=str(exc)))
                print(f'{name} {arm}: roster interruption', flush=True)
                continue
            live.save(run/'result.json', result)
            live.append(out/'completed.jsonl', result)
            print(f'{name} {arm}: complete', flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        failure = f'{type(exc).__name__}: {exc}'
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            live.terminate_group(server)
        except Exception as exc:
            errors.append(str(exc))
        if log:
            log.close()
        errors.extend(runtime.close(out))
        signal.signal(signal.SIGTERM, prior)
        summary = dict(status='stopped' if failure or errors else 'schedule_exhausted', failure=failure, cleanup_errors=errors,
                       attempted=len(live.rows(out/'attempts.jsonl')), completed=len(live.rows(out/'completed.jsonl')),
                       roster_interruptions=len(live.rows(out/'interrupted.jsonl')), finished_utc=live.utc(),
                       vm_stopped_by_runner=runtime.vm_stopped, owned_server_stopped=server is None or server.poll() is not None)
        live.save(out/'campaign.json', summary)
        print(json.dumps(summary), flush=True)
    return int(bool(failure or errors))


if __name__ == '__main__':
    raise SystemExit(main())
