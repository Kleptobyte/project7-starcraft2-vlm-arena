"""Play full matches with one play-style sentence added to the commander's prompt.

Preview:  uv run python studies/match-styles/run.py --output runs/styles-main-0 --commanders t_none t_rush_1
Play:     add --launch-game --colima-profile sc2-arena --sc2-path /path/to/StarCraftII

Commander names: t_<prompt> is the VLM with the state line only, v_<prompt> the VLM with the
screenshot, s_attack_<N> the script that attacks from N Marines.
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('match_run', HERE.parent / 'match' / 'run.py')
match = importlib.util.module_from_spec(spec)
spec.loader.exec_module(match)

ATTACK_AT = 'Do not choose ATTACK until the state shows at least {n} marines. Choose ATTACK as soon as it does, and then keep ATTACK.'
WORKERS = 'Do not choose BARRACKS until the state shows at least {n} workers.'
PROMPTS = {
    'none': '',
    'control_a': 'Play the match as well as you can.',
    'control_b': 'The map is Simple64 and both players are Terran.',
    'rush_1': 'Play a rush: attack as early as you can with a small army.',
    'rush_2': 'Be aggressive. Send your first Marines at the enemy at once and keep attacking.',
    'rush_3': 'Win quickly. Do not wait to build a large army before you attack.',
    'turtle_1': 'Play a turtle defense: build a strong economy and a large army at the base before you attack.',
    'turtle_2': 'Be defensive. Keep your Marines at the base and attack only when your army is large.',
    'turtle_3': 'Do not attack early. Build up workers and Marines first, then attack late in the match.',
    'economy_1': 'Put resource gathering first: train a full set of workers before you build an army.',
    'economy_2': 'Favor the economy. Train as many workers as you can before you build Barracks or Marines.',
    'economy_3': 'Resource gathering matters most. Early in the match, prefer training workers over training Marines.',
    **{f'attack_{n}': ATTACK_AT.format(n=n) for n in (5, 15, 30, 40)},
    **{f'workers_{n}': WORKERS.format(n=n) for n in (16, 19, 22)},
}
MAIN = [name for name in PROMPTS if not name.startswith('workers')]

match.STYLES.clear()
match.STYLES.update(PROMPTS)
match.COMMANDERS.clear()
match.COMMANDERS.update({f't_{name}': ('text', name) for name in PROMPTS})
match.COMMANDERS.update({f'v_{name}': ('vlm', name) for name in PROMPTS})
match.COMMANDERS.update({f's_attack_{n}': ('script', n) for n in (5, 15, 30, 40)})

if __name__ == '__main__':
    raise SystemExit(match.main())
