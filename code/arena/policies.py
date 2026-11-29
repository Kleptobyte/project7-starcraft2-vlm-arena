"""Shared, bounded tactical actions for scripted, VLM and later RL policies.

CONTINUE sends no command. HOLD actively orders hold-position. None is an
explicit controller-level no-op; it never passes as a model-generated command.
"""
import math
import random

try:
    from .contracts import Command, Decision
except ImportError:
    from contracts import Command, Decision

ACTION_NAMES = ('CONTINUE', 'HOLD', 'RETREAT_ALL', 'MOVE_LEFT', 'MOVE_RIGHT',
                'MOVE_UP', 'MOVE_DOWN', 'ATTACK_e1', 'ATTACK_e2', 'ATTACK_e3',
                'RETREAT_f1', 'RETREAT_f2', 'RETREAT_f3')
BASELINES = ('continue', 'hold', 'focus_fire', 'attack_once', 'nearest', 'retreat_weak', 'random')


def command_menu(state):
    friends = [u for u in state['units'] if u['side']=='friendly' and u['health']>0]
    enemies = [u for u in state['units'] if u['side']=='enemy' and u['health']>0]
    menu = {'CONTINUE': {'description':'Keep previous orders; issue no new command', 'decision':None}}
    if not friends:
        return menu
    ids = [u['id'] for u in friends]
    def add(key, description, action, actors=None, target=None, x=None, y=None):
        menu[key] = {'description':description, 'decision':Decision(actions=[Command(
            action=action, unit_ids=ids if actors is None else actors,
            target_id=target, x=x, y=y)], reason=description)}
    add('HOLD','All friendly Marines hold position','HOLD')
    add('RETREAT_ALL','All friendly Marines retreat from visible enemies','RETREAT')
    cx,cy = sum(u['x'] for u in friends)/len(friends),sum(u['y'] for u in friends)/len(friends)
    x0,y0,x1,y1 = state['bounds']
    for name,dx,dy in [('LEFT',-4,0),('RIGHT',4,0),('UP',0,4),('DOWN',0,-4)]:
        x,y = min(x1-.5,max(x0+.5,cx+dx)),min(y1-.5,max(y0+.5,cy+dy))
        add('MOVE_'+name,f'Move the squad to ({x:.2f}, {y:.2f})','MOVE',x=x,y=y)
    for unit in enemies:
        add('ATTACK_'+unit['id'],'Focus fire on '+unit['id'],'ATTACK',target=unit['id'])
    for unit in friends:
        add('RETREAT_'+unit['id'],unit['id']+' retreats; others keep their orders','RETREAT',actors=[unit['id']])
    # Fixed order and names across policies. Masks mean semantic availability;
    # pathability and staleness still require native validation at dispatch.
    return {name:menu[name] for name in ACTION_NAMES if name in menu}


def baseline_choice(name, state, rng=None, already_attacked=False):
    if name not in BASELINES:
        raise ValueError('Unknown baseline: '+name)
    menu = command_menu(state)
    if name=='continue' or len(menu)==1:return 'CONTINUE'
    if name=='attack_once' and already_attacked:return 'CONTINUE'
    if name=='hold':return 'HOLD'
    if name=='random':return (rng or random.Random(0)).choice(list(menu))
    friends = [u for u in state['units'] if u['side']=='friendly' and u['health']>0]
    enemies = [u for u in state['units'] if u['side']=='enemy' and u['health']>0]
    cx,cy = sum(u['x'] for u in friends)/len(friends),sum(u['y'] for u in friends)/len(friends)
    if name=='retreat_weak' and enemies:
        weak = min(friends,key=lambda u:(u['health']/u['health_max'],u['id']))
        if weak['health']/weak['health_max']<.4 and min(math.hypot(weak['x']-e['x'],weak['y']-e['y']) for e in enemies)<6:
            return 'RETREAT_'+weak['id']
    if enemies:
        key = (lambda u:(math.hypot(u['x']-cx,u['y']-cy),u['id'])) if name=='nearest' else (lambda u:(u['health'],u['id']))
        return 'ATTACK_'+min(enemies,key=key)['id']
    # Public map center, not the opponent's hidden position. This is a declared
    # search heuristic and can fail once the opponent leaves the central area.
    x0,y0,x1,y1 = state['bounds']
    dx,dy = (x0+x1)/2-cx,(y0+y1)/2-cy
    if max(abs(dx),abs(dy))<.5:return 'CONTINUE'
    return ('MOVE_RIGHT' if dx>0 else 'MOVE_LEFT') if abs(dx)>=abs(dy) else ('MOVE_UP' if dy>0 else 'MOVE_DOWN')


def serialize_decision(decision):
    return None if decision is None else decision.model_dump()
