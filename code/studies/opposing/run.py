"""Play the opposing-agents games: two VLM players with style instructions fight each other.

Preview:  uv run python studies/opposing/run.py --output runs/opposing
Play:     add --launch-game --colima-profile sc2-arena --sc2-path /path/to/StarCraftII
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
STYLES = {'rush': 'aggressive', 'turtle': 'cautious'}
MATCHUPS = (('rush', 'turtle'), ('turtle', 'rush'), ('rush', 'rush'), ('turtle', 'turtle'))
GAPS = (8, 10, 12)
FIRST_SEED = 2001


def setups():
    """Return the 24 starting setups: 12 layouts, each with two health seeds."""
    result = []
    for layout in ('line', 'stagger'):
        for swap in (False, True):
            for gap in GAPS:
                for k in (0, 1):
                    result.append({'setup': len(result), 'geometry': len(result) // 2, 'layout': layout, 'swap': swap,
                                   'gap': gap, 'seed': FIRST_SEED + len(result), 'order': '12' if k == 0 else '21'})
    return result


def schedule(count=24):
    """Return (setup, matchup) for every game. The matchup order rotates across setups."""
    games = []
    for s in setups()[:count]:
        shift = s['setup'] % len(MATCHUPS)
        games.extend((s, m) for m in MATCHUPS[shift:] + MATCHUPS[:shift])
    return games


def command(setup, matchup, extra):
    args = [sys.executable, str(CODE / 'arena/run_match.py'), *extra, '--policy', 'ollama', '--model', 'gemma4:latest',
            '--interface', 'index', '--realtime', '--schedule', 'independent', '--launch-game',
            '--p1-profile', STYLES[matchup[0]], '--p2-profile', STYLES[matchup[1]], '--seed', str(setup['seed']),
            '--gap', str(setup['gap']), '--layout', setup['layout'], '--health', 'mixed',
            '--request-order', setup['order']]
    return args + (['--swap-sides'] if setup['swap'] else [])


def outcome(folder):
    """Read one finished game. Return None if it must not count."""
    summary = json.loads((folder / 'summary.json').read_text())
    result = (summary.get('worker_result') or {}).get('duel_outcome')
    if not result or summary['model_response_errors'] or summary['cleanup_errors']:
        return None
    if summary['behavior_profiles'] is None or result['kind'] not in ('duel_elimination', 'game_time_limit'):
        return None
    return {'kind': result['kind'], 'winner': result['winner'], 'alive': result['alive'],
            'profiles': summary['behavior_profiles'], 'calls': summary['decisions_per_player'],
            'game_loop': summary['final_state']['players'][0]['game_loop']}


def utc():
    return datetime.now(timezone.utc).isoformat()


def append(path, row):
    with path.open('a') as stream:
        stream.write(json.dumps(row) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--setups', type=int, default=24, help='Play only the first N setups')
    p.add_argument('--ollama-binary', help='Model server binary; its folder is put first on PATH')
    p.add_argument('--launch-game', action='store_true')
    a, extra = p.parse_known_args()
    plan = schedule(a.setups)
    if not a.launch_game:
        print(json.dumps({'games': len(plan), 'launch': False}))
        return 0
    import hashlib
    output = a.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    if a.ollama_binary:
        env['PATH'] = str(Path(a.ollama_binary).parent) + os.pathsep + env['PATH']
    (output / 'manifest.json').write_text(json.dumps({
        'created_utc': utc(), 'games': len(plan),
        'files_sha256': {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ('run.py', 'protocol.md')},
        'match_runner_sha256': hashlib.sha256((CODE / 'arena/run_match.py').read_bytes()).hexdigest()}, indent=2) + '\n')
    started, completed, failures, failure = time.monotonic(), 0, 0, None
    try:
        for setup, matchup in plan:
            label = dict(setup, p1_style=matchup[0], p2_style=matchup[1])
            append(output / 'attempts.jsonl', dict(label, started=utc()))
            done = subprocess.run(command(setup, matchup, extra), cwd=CODE, env=env, capture_output=True, text=True,
                                  timeout=600)
            lines = [line for line in done.stdout.splitlines() if line.startswith('{')]
            folder = Path(json.loads(lines[-1])['output']) if lines and 'output' in json.loads(lines[-1]) else None
            result = outcome(folder) if folder and (folder / 'summary.json').exists() else None
            if result is None or result['profiles'] != [STYLES[s] for s in matchup]:
                failures += 1
                append(output / 'failed.jsonl', dict(label, folder=str(folder), returncode=done.returncode,
                                                     error=done.stderr[-300:], utc=utc()))
                print(json.dumps(dict(label, error='game did not count')), flush=True)
                if failures >= 3:
                    raise RuntimeError('Three consecutive failed games')
                continue
            failures = 0
            completed += 1
            append(output / 'completed.jsonl', dict(label, **result, folder=str(folder)))
            print(json.dumps({'setup': setup['setup'], 'p1': matchup[0], 'p2': matchup[1], 'winner': result['winner'],
                              'alive': result['alive']}), flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        failure = f'{type(exc).__name__}: {exc}'
    summary = {'status': 'complete' if not failure else 'stopped', 'finished_utc': utc(), 'completed': completed,
               'failure': failure, 'wall_seconds': time.monotonic() - started}
    (output / 'campaign.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    return int(bool(failure))


if __name__ == '__main__':
    raise SystemExit(main())
