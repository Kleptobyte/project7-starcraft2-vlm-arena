"""Build the fixed 72-game panel from geometry and health assignments only."""
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / 'inference' / 'plan.json'
ARMS = ('dense', 'event', 'script')


def draw_key(text):
    return sha256(('sc2-arena/opening-confirmation/v1/' + text).encode()).hexdigest()


def life(seed):
    hp = [45, 30, 15]
    random.Random(seed).shuffle(hp)
    return tuple(hp)


def build():
    src = json.loads(SOURCE.read_text())
    past = src['evaluation']['contexts']
    used = {c['seed'] for c in past + src['pilot']['contexts']}
    orders = list(permutations(ARMS))
    result = []
    for geometry in range(12):
        template = [c for c in past if c['geometry_index'] == geometry]
        reserved = {(tuple(c['expected_friendly_hp_by_spawn']), tuple(c['expected_enemy_hp_by_spawn'])) for c in template}
        for c in src['pilot']['contexts']:
            if all(c[k] == template[0][k] for k in ('layout','gap','swap_sides')):
                reserved.add((tuple(c['expected_friendly_hp_by_spawn']),tuple(c['expected_enemy_hp_by_spawn'])))
        for slot in (1, 2):
            for i in range(1024):
                seed = 1_000_000_000 + int(draw_key(f'{geometry}/{slot}/{i}'), 16) % 900_000_000
                health = (life(seed), life(seed + 1))
                if seed not in used and health not in reserved:
                    break
            else:
                raise ValueError('No unused health arrangement')
            used.add(seed)
            reserved.add(health)
            arm_order = orders[geometry % 6]
            c = {k: template[0][k] for k in ('geometry_index','layout','swap_sides','gap','health')}
            c.update(context_id=f'opening_{geometry:02d}_{slot}', seed=seed, seed_slot=slot,
                     expected_friendly_hp_by_spawn=list(health[0]), expected_enemy_hp_by_spawn=list(health[1]),
                     controller_order=(geometry+slot-1)%2, arm_order=list(arm_order if slot==1 else reversed(arm_order)))
            result.append(c)
    result.sort(key=lambda c:draw_key('order/'+c['context_id']))
    for i,c in enumerate(result,1): c['execution_position']=i
    return {'study':'live_opening_confirmation','question':src['question'],'model':src['model'],'clock':'realtime',
            'opening_loops':64,'period_loops':16,'poll_seconds':0.14,'game_seconds':25,'request_timeout_seconds':60,
            'game_wall_seconds':150,'campaign_wall_seconds':5400,'max_initial_displacement':1.0,
            'source_plan_sha256':sha256(SOURCE.read_bytes()).hexdigest(),
            'protocol_sha256':sha256((HERE/'protocol.md').read_bytes()).hexdigest(),
            'qualification':[],'evaluation':result}


if __name__=='__main__':
    print(json.dumps(build(),indent=2))
