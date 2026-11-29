"""Bounded native checks of reset, step, reward and close. Preview by default."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys

try:
    from .runtime import Runtime, add_runtime_arguments, remove_owned_container, snapshot_sources
    from .process_supervision import run_bounded
except ImportError:
    from runtime import Runtime, add_runtime_arguments, remove_owned_container, snapshot_sources
    from process_supervision import run_bounded

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent / 'runs'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_arguments(parser)
    parser.add_argument('--launch-game', action='store_true')
    parser.add_argument('--scenario', choices=['duel', 'cooperative'], default='duel')
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--max-steps', type=int, default=128)
    parser.add_argument('--game-seconds', type=float, default=30)
    parser.add_argument('--wall-seconds', type=float, default=180)
    parser.add_argument('--gap', type=float)
    parser.add_argument('--policy', choices=['focusfire', 'random', 'hold'], default='focusfire')
    parser.add_argument('--layout', choices=['line', 'stagger'], default='line')
    parser.add_argument('--health', choices=['full', 'mixed'], default='full')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--step-mul', type=int, default=8)
    parser.add_argument('--swap-sides', action='store_true')
    args = parser.parse_args()
    if args.gap is None:
        args.gap = 8 if args.scenario == 'cooperative' else 16
    if not (1 <= args.episodes <= 4 and 1 <= args.max_steps <= 256 and 0 < args.game_seconds <= 60
            and 6 <= args.gap <= 24 and 0 < args.wall_seconds <= 600 and 1 <= args.step_mul <= 64):
        parser.error('Limits: 1–4 episodes, 1–256 steps, 60 game seconds, 600 wall seconds/episode, gap 6–24, step_mul 1–64')
    if args.scenario == 'cooperative' and args.gap > 8:
        parser.error('Cooperative setup requires initial gap 6–8')
    try:
        runtime = Runtime(args)
    except ValueError as exc:
        parser.error(str(exc))
    plan = {'kind': 'RL interface check', 'arguments': vars(args), 'runtime': runtime.describe(),
            'paid_calls': False, 'model_calls': False, 'policy_training': False, 'downloads': False}
    if not args.launch_game:
        print(json.dumps({'status': 'preview_only', **plan}, indent=2))
        return
    runtime.validate()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    folder = RUNS / ('rl-' + stamp)
    folder.mkdir(parents=True)
    plan['source_sha256'] = snapshot_sources(ROOT, folder)
    plan['map_sha256'] = hashlib.sha256((runtime.game / 'Maps/Melee/Flat64.SC2Map').read_bytes()).hexdigest()
    name = 'sc2-arena-rl-' + stamp.lower().replace('.', '-')
    error = None
    summaries = []
    cleanup = []
    command_started = False
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def interrupted(*_):
        raise InterruptedError('Termination requested; cleaning up owned resources')

    signal.signal(signal.SIGTERM, interrupted)
    try:
        plan['container_image_id'] = runtime.start(folder)
        (folder / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
        arguments = ['--launch-game', '--scenario', args.scenario, '--output', f'/runs/rl-{stamp}/episodes',
                     '--episodes', str(args.episodes), '--max-steps', str(args.max_steps),
                     '--game-seconds', str(args.game_seconds), '--wall-seconds', str(args.wall_seconds),
                     '--gap', str(args.gap), '--policy', args.policy, '--layout', args.layout,
                     '--health', args.health, '--seed', str(args.seed), '--step-mul', str(args.step_mul)]
        if args.swap_sides:
            arguments.append('--swap-sides')
        command = runtime.native_command(name, ROOT, RUNS, f'/runs/rl-{stamp}/rl_env.py', arguments)
        command_started = True
        with (folder / 'native.log').open('w') as stream:
            result = run_bounded(command, env=runtime.environment, stdout=stream, stderr=subprocess.STDOUT,
                                 timeout=args.wall_seconds * args.episodes + 30, grace_seconds=15)
        if result.returncode:
            raise RuntimeError(f'Native RL check exited {result.returncode}')
        for path in sorted((folder / 'episodes').glob('*/rl_summary.json')):
            summary = json.loads(path.read_text())
            worker = summary.get('worker_result', {})
            events = [json.loads(line) for line in (path.parent / 'environment.jsonl').read_text().splitlines()]
            native_errors = sum(len(player['action_errors']) for event in events if event['type'] == 'native_events'
                                for player in event['players'])
            if summary.get('cleanup_error') or not worker.get('replay') or native_errors:
                raise RuntimeError('Native error, missing replay or failed RL cleanup')
            if summary['status'] not in ('duel_elimination', 'cooperative_elimination', 'game_time_limit', 'decision_limit'):
                raise RuntimeError('Unexpected RL episode status: ' + summary['status'])
            summaries.append({'episode': path.parent.name, 'status': summary['status'], 'steps': summary['steps'],
                              'returns': summary['returns'], 'outcome': worker.get('cooperative_outcome', worker.get('duel_outcome')),
                              'native_action_errors': native_errors})
        if len(summaries) != args.episodes:
            raise RuntimeError('Not every requested reset produced a completed episode')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if command_started:
            try:
                remove_owned_container(name, runtime.environment, runtime.context)
            except Exception as exc:
                cleanup.append({'resource': 'owned_container', 'error': str(exc)})
        cleanup.extend(runtime.close(folder))
        summary = {'status': 'failed' if error or cleanup else 'completed', 'error': error, 'episodes': summaries,
                   'initial_vm_status': runtime.initial_vm_status, 'cleanup_errors': cleanup,
                   'completed_utc': datetime.now(timezone.utc).isoformat(), 'policy_training': False}
        (folder / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps({'output': str(folder), **summary}), flush=True)
        signal.signal(signal.SIGTERM, previous_sigterm)
    if error or cleanup:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
