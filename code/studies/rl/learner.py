"""Tabular Monte Carlo learner for one squad.

The state is whether an enemy is visible and where the squad stands relative
to the map center. Both squads share one table.
"""
import math

ACTIONS = ('ATTACK_LOW', 'ATTACK_NEAR', 'HOLD', 'CONTINUE', 'MOVE_LEFT', 'MOVE_RIGHT', 'MOVE_UP', 'MOVE_DOWN',
           'RETREAT_ALL')
START = 0.5


def squads(view):
    friends = [u for u in view['units'] if u['side'] == 'friendly' and u['health'] > 0]
    enemies = [u for u in view['units'] if u['side'] == 'enemy' and u['health'] > 0]
    return friends, enemies


def center(friends):
    return sum(u['x'] for u in friends) / len(friends), sum(u['y'] for u in friends) / len(friends)


def features(view):
    """Return the table row for a view, such as 'seen left middle'."""
    friends, enemies = squads(view)
    x, y = center(friends)
    x0, y0, x1, y1 = view['bounds']
    dx, dy = x - (x0 + x1) / 2, y - (y0 + y1) / 2
    return ' '.join(('seen' if enemies else 'unseen',
                     'left' if dx < -1 else 'right' if dx > 1 else 'middle',
                     'low' if dy < -1 else 'high' if dy > 1 else 'middle'))


def options(view):
    """Map each available action to its key on the order menu."""
    friends, enemies = squads(view)
    keys = {a: a for a in ACTIONS if not a.startswith('ATTACK')}
    if enemies:
        x, y = center(friends)
        keys['ATTACK_LOW'] = 'ATTACK_' + min(enemies, key=lambda u: (u['health'], u['id']))['id']
        keys['ATTACK_NEAR'] = 'ATTACK_' + min(enemies, key=lambda u: (math.hypot(u['x'] - x, u['y'] - y), u['id']))['id']
    return keys


class Learner:
    def __init__(self, table=None):
        self.table = table or {}

    def value(self, state, action):
        return self.table.get(state, {}).get(action, START)

    def choose(self, view, epsilon, rng):
        """Return the table row, the action and the menu key."""
        state, keys = features(view), options(view)
        allowed = [a for a in ACTIONS if a in keys]
        if rng.random() < epsilon:
            action = rng.choice(allowed)
        else:
            action = max(allowed, key=lambda a: self.value(state, a))
        return state, action, keys[action]

    def update(self, episode, reward, step):
        """Move each state and action visited in a game toward the game's reward."""
        for state, action in dict.fromkeys(episode):
            old = self.value(state, action)
            self.table.setdefault(state, {})[action] = old + step * (reward - old)
