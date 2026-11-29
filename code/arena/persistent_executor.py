"""Suppress redundant commands using only the current observed native orders.

Inputs are the visible state dictionaries emitted by the arena worker. A command
is redundant only when each suppressed unit has exactly one matching order;
reissuing a command would clear a longer queue. No acceptance history is cached.
"""
import math

import numpy as np

try:
    from .contracts import ATTACK, MOVE, HOLD_POSITION, Decision, Observation, Unit, validate_decision
except ImportError:
    from contracts import ATTACK, MOVE, HOLD_POSITION, Decision, Observation, Unit, validate_decision


MOVE_TOLERANCE = 0.1


def _matches(command, orders):
    if not isinstance(orders, list) or len(orders) != 1 or not isinstance(orders[0], dict):
        return False
    order = orders[0]
    ability = order.get('ability_id')
    if type(ability) is not int:
        return False
    if command.action == 'ATTACK':
        return ability == ATTACK and order.get('target_id') == command.target_id
    if command.action == 'HOLD':
        return ability == HOLD_POSITION
    if command.action == 'MOVE' and ability == MOVE:
        x, y = order.get('x'), order.get('y')
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (x, y)):
            return False
        return math.hypot(command.x - x, command.y - y) <= MOVE_TOLERANCE
    # RETREAT computes a new destination from current positions at dispatch.
    return False


def filter_decision(decision: Decision | None, state: dict) -> tuple[Decision | None, dict]:
    """Return a detached decision and a JSON-compatible suppression audit.

    ``None`` means CONTINUE. Every nonempty decision is validated in full before
    inspecting orders, so suppression cannot conceal invalid actors or targets.
    Missing or ambiguous orders retain the requested command. MOVE comparisons
    use Euclidean distance in SC2 world coordinates with a 0.1-unit tolerance.
    The worker must still perform its normal validation and acceptance checks.
    """
    audit = {
        'status': 'continue_input' if decision is None else 'unchanged',
        'source_loop': state.get('game_loop'),
        'move_tolerance': MOVE_TOLERANCE,
        'requested_commands': 0,
        'remaining_commands': 0,
        'requested_actors': 0,
        'remaining_actors': 0,
        'suppressed_actors': 0,
        'suppressed_actor_ids': [],
        'commands': [],
    }
    if decision is None:
        return None, audit

    observation = Observation(
        game_loop=state.get('game_loop', 0),
        rgb=np.empty((0, 0, 3), dtype=np.uint8),
        units=tuple(Unit(
            id=u['id'], tag=u.get('tag', 0), side=u['side'],
            health=u['health'], health_max=u['health_max'], x=u['x'], y=u['y'],
        ) for u in state['units']),
        bounds=tuple(state['bounds']),
    )
    validate_decision(decision, observation)
    metadata = state.get('metadata')
    own_orders = metadata.get('own_orders', {}) if isinstance(metadata, dict) else {}
    if not isinstance(own_orders, dict):
        own_orders = {}

    remaining = []
    for index, command in enumerate(decision.actions):
        suppressed = [unit_id for unit_id in command.unit_ids
                      if _matches(command, own_orders.get(unit_id))]
        retained = [unit_id for unit_id in command.unit_ids if unit_id not in suppressed]
        if retained:
            remaining.append(command.model_copy(update={'unit_ids': retained}, deep=True))
        audit['commands'].append({
            'command_index': index,
            'action': command.action,
            'requested_actor_ids': list(command.unit_ids),
            'remaining_actor_ids': retained,
            'suppressed_actor_ids': suppressed,
            'requested_actors': len(command.unit_ids),
            'remaining_actors': len(retained),
            'suppressed_actors': len(suppressed),
            'suppression_reason': 'matching_observed_order' if suppressed else None,
            'retention_reason': (
                'retreat_recomputed_at_dispatch' if command.action == 'RETREAT'
                else 'no_unambiguous_matching_observed_order'
            ) if retained else None,
        })
        audit['suppressed_actor_ids'].extend(suppressed)
        audit['requested_actors'] += len(command.unit_ids)
        audit['remaining_actors'] += len(retained)
    audit['requested_commands'] = len(decision.actions)
    audit['remaining_commands'] = len(remaining)
    audit['suppressed_actors'] = len(audit['suppressed_actor_ids'])
    if not remaining:
        audit['status'] = 'all_suppressed'
        return None, audit
    if audit['suppressed_actors']:
        audit['status'] = 'partially_suppressed'
    return Decision(actions=remaining, reason=decision.reason), audit
