"""Shared observation and command contracts; positions use SC2 world coordinates."""
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class Unit:
    id: str
    tag: int
    side: Literal["friendly", "enemy"]
    health: float
    health_max: float
    x: float
    y: float


@dataclass
class Observation:
    game_loop: int
    rgb: np.ndarray
    units: tuple[Unit, ...]
    bounds: tuple[float, float, float, float]
    outcome: str | None = None
    dead_tags: tuple[int, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def state_dict(self) -> dict[str, Any]:
        return {
            "game_loop": self.game_loop,
            "units": [asdict(unit) for unit in self.units],
            "bounds": list(self.bounds),
            "outcome": self.outcome,
            "dead_tags": list(self.dead_tags),
            "metadata": self.metadata,
            "coordinates": "SC2 world coordinates; x increases right, y increases up",
        }


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["ATTACK", "MOVE", "RETREAT", "HOLD"]
    unit_ids: list[str] = Field(min_length=1, max_length=3)
    target_id: str | None
    x: float | None
    y: float | None


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actions: list[Command] = Field(min_length=1, max_length=3)
    reason: str = Field(min_length=1, max_length=600)

import math

def validate_decision(decision: Decision, observation: Observation) -> list[Command]:
    units = {unit.id: unit for unit in observation.units if unit.health > 0}
    assigned: set[str] = set()
    x0, y0, x1, y1 = observation.bounds
    for command in decision.actions:
        for unit_id in command.unit_ids:
            if unit_id not in units or units[unit_id].side != "friendly":
                raise ValueError(f"Unknown or unavailable friendly unit: {unit_id}")
            if unit_id in assigned:
                raise ValueError(f"Multiple commands for unit: {unit_id}")
            assigned.add(unit_id)
        if command.action == "ATTACK":
            target = units.get(command.target_id)
            if target is None or target.side != "enemy":
                raise ValueError("Attack target must be a currently visible living enemy")
            if command.x is not None or command.y is not None:
                raise ValueError("ATTACK takes target_id, not coordinates")
        elif command.action == "MOVE":
            if command.target_id is not None:
                raise ValueError("MOVE does not take a target_id")
            if command.x is None or command.y is None:
                raise ValueError("MOVE requires x and y")
            if not math.isfinite(command.x) or not math.isfinite(command.y):
                raise ValueError("MOVE coordinates must be finite")
            if not (x0 <= command.x < x1 and y0 <= command.y < y1):
                raise ValueError("MOVE coordinates outside playable area")
        elif any(value is not None for value in (command.target_id, command.x, command.y)):
            raise ValueError("HOLD and RETREAT take only friendly unit IDs")
    return decision.actions


def hold_decision(observation: Observation, reason: str) -> Decision:
    ids = [unit.id for unit in observation.units if unit.side == "friendly" and unit.health > 0]
    if not ids:
        raise ValueError("No living friendly units available")
    return Decision(actions=[Command(action="HOLD", unit_ids=ids, target_id=None, x=None, y=None)], reason=reason)

# Blizzard raw-command ability IDs (not feature-layer action indices).
ATTACK, MOVE, HOLD_POSITION = 23, 16, 18


def unit_action(ability, tags, *, target=None, point=None):
    from s2clientprotocol import common_pb2, raw_pb2, sc2api_pb2
    command = raw_pb2.ActionRawUnitCommand(
        ability_id=ability, unit_tags=tags, queue_command=False)
    if target is not None:
        command.target_unit_tag = target
    if point is not None:
        command.target_world_space_pos.CopyFrom(common_pb2.Point2D(x=point[0], y=point[1]))
    return sc2api_pb2.Action(action_raw=raw_pb2.ActionRaw(unit_command=command))
