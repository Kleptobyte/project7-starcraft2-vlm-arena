"""Pure, per-squad query timing for stepped evaluation.

Skipping a query means continuing native orders, never issuing HOLD.  This
module does not run a policy or the game.  ``evaluate`` is read-only;
``record_query`` counts an actual request (including a failed request) and
acknowledges the observation on which it was made.

Event comparisons use only visible enemies and owned living units.  A missing
enemy is unavailable, not confirmed dead.  Order completion is deliberately
conservative: an authoritative nonempty order list at the last query must
become an explicitly empty list.  Proposed commands are not proof of orders.
"""
from __future__ import annotations

import math
from numbers import Integral


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _tick(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("tick must be a nonnegative integer")
    return int(value)


def _observation(state):
    health, enemies = {}, set()
    for unit in state.get("units", []):
        value = float(unit["health"])
        if not math.isfinite(value) or value < 0:
            raise ValueError("Unit health must be finite and nonnegative")
        if value <= 0:
            continue
        if unit["side"] == "friendly":
            health[unit["id"]] = value
        elif unit["side"] == "enemy":
            enemies.add(unit["id"])
    orders = state.get("metadata", {}).get("own_orders")
    # None/missing means unavailable instrumentation, not an idle squad.
    return health, frozenset(enemies), orders


class QuerySchedule:
    """One independent query schedule per squad and episode.

    Periodic queries occur on absolute ticks divisible by ``period``, with an
    initial request even if the first active observation is at another tick.
    Only sparse modes enforce ``sparse_request_cap``.  The runner bounds dense
    requests through the common episode tick/game-time limits.

    Pass the immediately preceding native-step dispatch to ``evaluate``.
    When dispatch source/validation loops are supplied, failures predating the
    last query are ignored.  A failure lacking a loop is treated as current.
    """

    def __init__(self, mode, period=4, max_silent_ticks=4,
                 damage_fraction=.25, sparse_request_cap=18):
        if mode not in ("dense", "periodic", "event"):
            raise ValueError("mode must be dense, periodic or event")
        self.mode = mode
        self.period = _positive_int(period, "period")
        self.max_silent_ticks = _positive_int(max_silent_ticks, "max_silent_ticks")
        if isinstance(damage_fraction, bool):
            raise ValueError("damage_fraction must be in (0, 1]")
        self.damage_fraction = float(damage_fraction)
        if not math.isfinite(self.damage_fraction) or not 0 < self.damage_fraction <= 1:
            raise ValueError("damage_fraction must be in (0, 1]")
        self.sparse_request_cap = _positive_int(sparse_request_cap, "sparse_request_cap")
        self.query_count = 0
        self.last_query_tick = None
        self._last_query_loop = None
        self._health = {}
        self._visible_enemies = frozenset()
        self._ordered_units = frozenset()
        self._attack_by_unit = {}

    def _dispatch_failed(self, dispatch):
        if not dispatch:
            return False
        source = dispatch.get("source_loop", dispatch.get("validation_loop"))
        if (source is not None and self._last_query_loop is not None
                and source < self._last_query_loop):
            return False
        status = dispatch.get("status", "")
        return bool(
            dispatch.get("validation_error")
            or dispatch.get("error")
            or status in ("engine_rejected", "partially_accepted", "fallback_submitted",
                          "invalid", "rejected", "discarded_before_dispatch")
            or dispatch.get("origin") in ("validation_fallback", "format_fallback")
            or (dispatch.get("submitted_commands", 0) > 0
                and dispatch.get("native_fully_accepted") is False)
        )

    def evaluate(self, state, tick, previous_dispatch=None):
        tick = _tick(tick)
        if self.last_query_tick is not None and tick < self.last_query_tick:
            raise ValueError("tick predates the last query")
        health, visible, orders = _observation(state)
        age = None if self.last_query_tick is None else tick - self.last_query_tick
        cap = None if self.mode == "dense" else self.sparse_request_cap
        exhausted = cap is not None and self.query_count >= cap
        # Sum losses per unit: healing of one unit cannot hide another's damage.
        loss = sum(max(0., before - health.get(unit, 0.))
                   for unit, before in self._health.items())
        threshold = self.damage_fraction * sum(self._health.values())
        result = {"query": False, "reasons": [], "mode": self.mode, "tick": tick,
                  "queries_used": self.query_count, "request_cap": cap,
                  "budget_exhausted": exhausted, "ticks_since_query": age,
                  "owned_units": sorted(health), "visible_enemies": sorted(visible),
                  "health_loss": loss, "damage_threshold": threshold}
        reasons = result["reasons"]
        if not health:
            reasons.append("inactive_squad")
        elif exhausted:
            reasons.append("budget_exhausted")
        elif age == 0:
            reasons.append("already_queried")
        elif self.last_query_tick is None:
            reasons.append("first_query")
            result["query"] = True
        elif self.mode == "dense":
            reasons.append("dense_tick")
            result["query"] = True
        elif self.mode == "periodic":
            due = tick % self.period == 0
            reasons.append("periodic_tick" if due else "periodic_wait")
            result["query"] = due
        else:
            if set(health) != set(self._health):
                reasons.append("owned_roster_changed")
            if visible != self._visible_enemies:
                reasons.append("visible_enemies_changed")
            targets = set(self._attack_by_unit.values())
            if orders is not None:
                targets.update(order["target_id"] for unit in health
                               for order in orders.get(unit, [])
                               if order.get("target_id"))
            # Only a newly unavailable target triggers.  A query followed by
            # CONTINUE acknowledges its absence without declaring it dead.
            if targets & (self._visible_enemies - visible):
                reasons.append("target_unavailable")
            if self._dispatch_failed(previous_dispatch):
                reasons.append("dispatch_failed")
            if age >= 2 and threshold > 0 and loss >= threshold:
                reasons.append("damage_threshold")
            if (orders is not None
                    and any(unit in health and orders.get(unit) == []
                            for unit in self._ordered_units)):
                reasons.append("orders_completed")
            if age >= self.max_silent_ticks:
                reasons.append("max_silent_ticks")
            result["query"] = bool(reasons)
            if not reasons:
                reasons.append("awaiting_event")
        return result

    def record_query(self, state, tick, selected_choice, decision=None):
        """Count an actual query, even on error, and copy its input baseline.

        ``decision`` may be a serialized Decision or a Decision object.  It
        tracks attack intent for partial squad commands; it never substitutes
        for authoritative order lists when detecting completed orders.
        """
        tick = _tick(tick)
        if self.last_query_tick is not None and tick <= self.last_query_tick:
            raise ValueError("Each recorded query must have a later tick")
        health, visible, orders = _observation(state)
        if not health:
            raise ValueError("Cannot record a model query for an inactive squad")
        attacks = {unit: target for unit, target in self._attack_by_unit.items()
                   if unit in health}
        if orders is not None:
            for unit in health:
                targets = [order.get("target_id") for order in orders.get(unit, [])
                           if order.get("target_id")]
                if targets:
                    attacks[unit] = targets[0]
        if decision is not None:
            data = decision.model_dump() if hasattr(decision, "model_dump") else decision
            for command in data.get("actions", []):
                for unit in command.get("unit_ids", []):
                    if unit not in health:
                        continue
                    if command.get("action") == "ATTACK" and command.get("target_id"):
                        attacks[unit] = command["target_id"]
                    else:
                        attacks.pop(unit, None)
        elif isinstance(selected_choice, str):
            if selected_choice.startswith("ATTACK_"):
                attacks = dict.fromkeys(health, selected_choice[len("ATTACK_"):])
            elif selected_choice in ("HOLD", "RETREAT_ALL") or selected_choice.startswith("MOVE_"):
                attacks = {}
            elif selected_choice.startswith("RETREAT_"):
                attacks.pop(selected_choice[len("RETREAT_"):], None)
            # CONTINUE and query errors preserve the last explicit intent.
        self.query_count += 1
        self.last_query_tick = tick
        self._last_query_loop = state.get("game_loop")
        self._health = dict(health)
        self._visible_enemies = visible
        self._ordered_units = frozenset(unit for unit in health
                                        if orders is not None and orders.get(unit))
        self._attack_by_unit = attacks
