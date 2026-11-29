"""A small, synchronous, squad-level RL interface to the SC2 combat environments.

This is a custom parallel interface, not a SMACv2 or PettingZoo implementation.
It launches no game on import. Native execution belongs inside the Linux SC2 container; the default CLI only prints the contract. No policy is
trained here. Each reset starts fresh native clients and preserves its evidence.

reset(seed=...) -> observations, infos
step({"p1": action_index, "p2": action_index}) ->
    observations, rewards, terminations, truncations, infos

Both players submit from the same simulation loop before the next fixed step.
The policy-facing observation contains that player's RGB, owned units, and
currently visible enemies. The wrapper uses the worker's separate adjudicator
only for sparse terminal rewards. A trainer must pass each policy only its own
observation; the joint return is not permission to disclose the opponent's view.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
from typing import Callable
from uuid import uuid4

import numpy as np
from dm_env import specs
from PIL import Image

try:
    from .policies import ACTION_NAMES, command_menu
except ImportError:
    from policies import ACTION_NAMES, command_menu


ROOT = Path(__file__).resolve().parent
AGENTS = ("p1", "p2")
IMAGE_SHAPE = (480, 640, 3)
UNIT_FEATURES = ("present", "health_fraction", "world_x_fraction", "world_y_fraction")


class ArenaProtocolError(RuntimeError):
    """A broken environment/observation contract, not a learning outcome."""


def _default_duel_factory(**kwargs):
    # PySC2/native imports remain lazy: importing this adapter never starts SC2.
    try:
        from .worker import Duel
    except ImportError:
        from worker import Duel
    return Duel(**kwargs)


def _default_cooperative_factory(**kwargs):
    try:
        from .cooperative_worker import Cooperative
    except ImportError:
        from cooperative_worker import Cooperative
    return Cooperative(**kwargs)


class DuelParallelEnv:
    """Two squad actors, fixed actions, visible-state observations, sparse rewards.

    Action masks express semantic availability, not a pathfinding guarantee.
    SC2 still validates movement and execution. CONTINUE sends no command;
    HOLD actively sets hold-position. No dense, privileged reward is used.

    `terminated=True` means observed elimination strictly before the game-time
    limit. `truncated=True` means a game, decision, or wall limit; reward is zero
    and `bootstrap_discount=1`. Native engine termination outside the scenario
    contract raises instead of silently becoming a training example.

    The wall limit is checked between synchronous operations. An external
    process supervisor is still required for a hard timeout on a hung RPC.
    A terminal outcome returned by an in-flight RPC remains terminal even if
    that RPC exceeds the wall budget; bootstrapping from an observed terminal
    state would be invalid. The overrun is recorded separately. The declared
    game-time horizon retains its conservative censoring precedence.
    """

    possible_agents = AGENTS

    def __init__(self, output_root=ROOT.parent / "runs", *, game_seconds=40.0,
                 step_mul=8, gap=8.0, swap_sides=False, max_steps=256,
                 layout="line", health="full", scenario="duel",
                 wall_seconds=180.0, include_rgb=True,
                 duel_factory: Callable | None = None, clock: Callable = time.monotonic):
        if not 0 < game_seconds <= 120 or not math.isfinite(game_seconds):
            raise ValueError("game_seconds must be finite and in (0, 120]")
        if isinstance(step_mul, bool) or not isinstance(step_mul, numbers.Integral) or not 1 <= step_mul <= 224:
            raise ValueError("step_mul must be an integer in [1, 224]")
        if isinstance(max_steps, bool) or not isinstance(max_steps, numbers.Integral) or not 1 <= max_steps <= 1000:
            raise ValueError("max_steps must be an integer in [1, 1000]")
        if not math.isfinite(wall_seconds) or not 0 < wall_seconds <= 600:
            raise ValueError("wall_seconds must be finite and in (0, 600]")
        if not math.isfinite(gap) or not 6 <= gap <= 24:
            raise ValueError("gap must be finite and in [6, 24]")
        if layout not in ("line", "stagger") or health not in ("full", "mixed"):
            raise ValueError("Unsupported layout/health scenario")
        if scenario not in ("duel", "cooperative"):
            raise ValueError("Unsupported scenario")
        self.scenario = scenario
        if scenario == "cooperative" and gap > 8:
            raise ValueError("Cooperative gap must be 6–8 for initial visible enemy roster verification")
        self.output_root = Path(output_root)
        self.game_seconds, self.step_mul = float(game_seconds), int(step_mul)
        self.gap, self.swap_sides = float(gap), bool(swap_sides)
        self.layout, self.health = layout, health
        self.max_steps, self.wall_seconds = int(max_steps), float(wall_seconds)
        self.include_rgb = bool(include_rgb)
        self.action_names = tuple(ACTION_NAMES)
        if len(self.action_names) != len(set(self.action_names)):
            raise ValueError("Action labels must be unique")
        self._factory = duel_factory or (_default_cooperative_factory if scenario == "cooperative" else _default_duel_factory)
        self._clock = clock
        self._duel = None
        self._state = None
        self._started = None
        self._start_loop = None
        self._steps = 0
        self._reason = "not_started"
        self._returns = {agent: 0.0 for agent in AGENTS}
        self._last_close = None
        self._episode_dir = None
        self._seed = None
        self.agents = ()

    @property
    def episode_dir(self):
        return self._episode_dir

    def action_spec(self, agent):
        self._require_agent(agent)
        return specs.DiscreteArray(len(self.action_names), dtype=np.int32, name="squad_action")

    def observation_spec(self, agent):
        self._require_agent(agent)
        result = {
            "units": specs.BoundedArray((2, 3, 4), np.float32, 0.0, 1.0, name="own_and_visible_enemy_units"),
            "action_mask": specs.BoundedArray((len(self.action_names),), np.bool_, False, True, name="semantic_action_mask"),
            "game_loop": specs.BoundedArray((), np.int64, 0, np.iinfo(np.int64).max, name="game_loop"),
        }
        if self.include_rgb:
            result["rgb"] = specs.BoundedArray(IMAGE_SHAPE, np.uint8, 0, 255, name="native_rgb")
        if self.scenario == "cooperative":
            result["allies"] = specs.BoundedArray((3, 4), np.float32, 0.0, 1.0, name="read_only_teammate_units")
        return result

    @staticmethod
    def _require_agent(agent):
        if agent not in AGENTS:
            raise ValueError(f"Unknown agent: {agent!r}")

    def _validate_state(self, state):
        if not isinstance(state, dict) or state.get("type") != "state" or len(state.get("players", [])) != 2:
            raise ArenaProtocolError("Expected two-player state")
        loops = [p.get("game_loop") for p in state["players"]]
        if any(type(loop) is not int or loop < 0 for loop in loops) or loops[0] != loops[1]:
            raise ArenaProtocolError("Synchronous learning requires equal nonnegative game loops")
        if self._state is not None and loops[0] <= self._state["players"][0]["game_loop"]:
            raise ArenaProtocolError("A synchronous native step did not advance the simulation clock")
        for i, player in enumerate(state["players"]):
            expected_native = 1 if self.scenario == "cooperative" else i + 1
            native_id = player.get("native_player_id", expected_native)
            if type(native_id) is not int or native_id != expected_native:
                raise ArenaProtocolError("Native player order changed")
            if self.scenario == "cooperative":
                controller_id = player.get("logical_controller_id")
                if ("native_player_id" not in player or type(controller_id) is not int or
                        controller_id != i + 1):
                    raise ArenaProtocolError("Cooperative controller identity changed")

    def _encode_player(self, player, *, ended=False):
        features = np.zeros((2, 3, 4), dtype=np.float32)
        bounds = player.get("bounds", [])
        if len(bounds) != 4 or not all(math.isfinite(v) for v in bounds):
            raise ArenaProtocolError("Invalid playable bounds")
        x0, y0, x1, y1 = bounds
        if x1 <= x0 or y1 <= y0:
            raise ArenaProtocolError("Empty playable bounds")
        seen = set()
        for unit in player.get("units", []):
            side = unit.get("side")
            uid = unit.get("id")
            prefix = "f" if side == "friendly" else "e" if side == "enemy" else None
            if prefix is None or uid not in {prefix + str(i) for i in range(1, 4)} or uid in seen:
                raise ArenaProtocolError("Unexpected or duplicate unit alias for fixed three-unit scenario")
            seen.add(uid)
            health, health_max = unit["health"], unit["health_max"]
            x, y = unit["x"], unit["y"]
            if not all(math.isfinite(v) for v in (health, health_max, x, y)) or health_max <= 0:
                raise ArenaProtocolError("Invalid unit measurement")
            if not 0 < health <= health_max or not (x0 <= x <= x1 and y0 <= y <= y1):
                raise ArenaProtocolError("Unit measurements outside declared bounds")
            features[0 if side == "friendly" else 1, int(uid[1:]) - 1] = (
                1, health / health_max, (x - x0) / (x1 - x0), (y - y0) / (y1 - y0))
        menu = {} if ended else command_menu(player)
        unknown = set(menu) - set(self.action_names)
        if unknown:
            raise ArenaProtocolError(f"Menu is outside frozen action space: {sorted(unknown)}")
        obs = {"units": features,
               "action_mask": np.asarray([name in menu for name in self.action_names], dtype=np.bool_),
               "game_loop": np.asarray(player["game_loop"], dtype=np.int64)}
        if self.scenario == "cooperative":
            allies = np.zeros((3, 4), dtype=np.float32)
            seen_allies = set()
            for unit in player.get("metadata", {}).get("allied_units", []):
                uid = unit.get("id")
                if uid not in ("a1", "a2", "a3") or uid in seen_allies:
                    raise ArenaProtocolError("Unexpected or duplicate allied unit alias")
                seen_allies.add(uid)
                hp, maximum, x, y = (unit[k] for k in ("health", "health_max", "x", "y"))
                if (not all(math.isfinite(v) for v in (hp, maximum, x, y)) or
                        not 0 < hp <= maximum or not (x0 <= x <= x1 and y0 <= y <= y1)):
                    raise ArenaProtocolError("Invalid allied unit measurement")
                allies[int(uid[1:])-1] = (1, hp/maximum, (x-x0)/(x1-x0), (y-y0)/(y1-y0))
            obs["allies"] = allies
        if self.include_rgb:
            frame = player.get("frame")
            if not isinstance(frame, str) or Path(frame).name != frame:
                raise ArenaProtocolError("Expected an episode-local frame filename")
            path = self._episode_dir / frame
            payload = path.read_bytes()
            expected = player.get("frame_sha256")
            if not expected or hashlib.sha256(payload).hexdigest() != expected:
                raise ArenaProtocolError("Native frame hash mismatch")
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
            if rgb.shape != IMAGE_SHAPE:
                raise ArenaProtocolError(f"Unexpected RGB shape: {rgb.shape}")
            obs["rgb"] = rgb
        return obs

    def _observations(self, state, *, ended=False):
        return {agent: self._encode_player(state["players"][i], ended=ended)
                for i, agent in enumerate(AGENTS)}

    def _infos(self, state, reason, *, terminated=False, source_loops=None):
        details = {d["player_id"]: d for d in state.get("dispatch_results", [])}
        infos = {}
        for i, agent in enumerate(AGENTS):
            detail = details.get(i + 1, {})
            infos[agent] = {
                "termination_reason": reason,
                "bootstrap_discount": 0.0 if terminated else 1.0,
                "wall_budget_exceeded": self._clock() - self._started >= self.wall_seconds,
                "observed_loop": state["players"][i]["game_loop"],
                "source_loop": None if source_loops is None else source_loops[i],
                "dispatch": {key: detail[key] for key in (
                    "status", "validation_error", "accepted_commands", "pruned_actor_ids") if key in detail},
                "frame": state["players"][i].get("frame"),
            }
        return infos

    def reset(self, *, seed=17):
        if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or not 0 <= seed <= 2**31 - 1:
            raise ValueError("seed must be an integer in [0, 2**31-1]")
        if self._duel is not None:
            self.close()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self._episode_dir = self.output_root / (stamp + "_" + uuid4().hex[:8])
        self._episode_dir.mkdir(parents=True, exist_ok=False)
        self._seed, self._steps, self._state = int(seed), 0, None
        self._returns = {agent: 0.0 for agent in AGENTS}
        self._reason, self._last_close = "initializing", None
        self._started = self._clock()
        plan = {
            "schema_version": 2, "seed": self._seed, "mode": "synchronous_stepped", "scenario": self.scenario,
            "game_seconds": self.game_seconds, "step_mul": self.step_mul,
            "gap": self.gap, "swap_sides": self.swap_sides,
            "layout": self.layout, "health": self.health,
            "max_steps": self.max_steps, "wall_seconds": self.wall_seconds,
            "actions": list(self.action_names), "unit_features": list(UNIT_FEATURES),
            "include_rgb": self.include_rgb,
            "reward": ("Both agents: team win +1, team loss -1, simultaneous elimination 0; otherwise 0" if self.scenario == "cooperative" else "terminal win +1, loss -1, simultaneous elimination 0; all other transitions 0"),
            "deadline_policy": "Game horizon censors first-observed outcomes at/after its limit; wall budget stops new dispatch but honors an observed pre-horizon terminal outcome from an in-flight RPC",
            "scope": "Custom two-squad RL interface; no trained policy, no SMACv2 or PettingZoo compatibility claim",
            "reset_cost": "Fresh native clients per episode; no persistent game reset or parallel rollout farm",
            "source_sha256": {},
            "imported_project_sources": {},
        }
        source_names = [p.name for p in sorted(ROOT.glob("*.py"))]
        for name in source_names:
            source = ROOT / name
            if source.exists():
                payload = source.read_bytes()
                (self._episode_dir / name).write_bytes(payload)
                plan["source_sha256"][name] = hashlib.sha256(payload).hexdigest()
        (self._episode_dir / "rl_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        try:
            self._duel = self._factory(output=self._episode_dir, realtime=False,
                                       game_seconds=self.game_seconds, step_mul=self.step_mul,
                                       seed=self._seed, gap=self.gap, swap_sides=self.swap_sides,
                                       layout=self.layout, health=self.health)
            # Hash the files actually imported by the worker and shared policy
            # code. This also exposes a mismatched container PYTHONPATH so the evidence identifies the actual package used.
            for module_name in ("contracts", "arena.contracts"):
                module = sys.modules.get(module_name)
                path = Path(module.__file__).resolve() if module is not None and getattr(module, "__file__", None) else None
                if path is not None and path.is_file():
                    plan["imported_project_sources"][module_name] = {
                        "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            (self._episode_dir / "rl_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
            state = self._duel.open()
            self._validate_state(state)
            if state.get("terminal"):
                raise ArenaProtocolError("Scenario ended during reset")
            if self._clock() - self._started >= self.wall_seconds:
                raise TimeoutError("Wall-time budget exhausted during reset")
            self._start_loop = state["players"][0]["game_loop"]
            observations = self._observations(state)
            self._state, self._reason, self.agents = state, "running", AGENTS
            return observations, self._infos(state, "running")
        except Exception as exc:
            self._reason = f"environment_error: {type(exc).__name__}: {exc}"
            try:
                self.close()
            except Exception:
                # close() preserves cleanup_error separately; retain the
                # original initialization failure as the raised exception.
                pass
            raise

    def _ending(self, state):
        terminal = state.get("terminal")
        if terminal is not None and (not isinstance(terminal, dict) or not terminal.get("kind")):
            raise ArenaProtocolError("Malformed scenario outcome")
        kind = terminal.get("kind") if terminal is not None else None
        elimination = "cooperative_elimination" if self.scenario == "cooperative" else "duel_elimination"
        if kind not in (None, elimination, "game_time_limit", "engine_ended"):
            raise ArenaProtocolError(f"Unknown scenario outcome: {kind}")
        if kind == "engine_ended":
            raise ArenaProtocolError("Native engine ended outside the duel contract")
        if kind == "duel_elimination" and (
                "winner" not in terminal or
                (terminal["winner"] is not None and
                 (type(terminal["winner"]) is not int or terminal["winner"] not in (1, 2)))):
            raise ArenaProtocolError("Invalid or missing duel winner")
        if kind == "cooperative_elimination" and (
                "winner" not in terminal or terminal["winner"] not in ("agents", "bot", None)):
            raise ArenaProtocolError("Invalid or missing cooperative winner")
        elapsed = state["players"][0]["game_loop"] - self._start_loop
        # Conservative deadline: a victory first observed at/after the horizon
        # cannot be assigned to the unobserved interval before that horizon.
        if kind == "game_time_limit" or elapsed >= self.game_seconds * 22.4:
            return False, True, "game_time_limit"
        if kind == elimination:
            return True, False, elimination
        if self._clock() - self._started >= self.wall_seconds:
            return False, True, "wall_time_limit"
        if self._steps >= self.max_steps:
            return False, True, "decision_limit"
        return False, False, "running"

    def step(self, actions):
        if self._duel is None or self.agents != AGENTS or self._state is None:
            raise RuntimeError("Call reset before stepping; completed episodes require another reset")
        if not isinstance(actions, dict) or set(actions) != set(AGENTS):
            raise ValueError("Exactly one action for each of p1 and p2 is required")
        decisions, indices = [], {}
        for i, agent in enumerate(AGENTS):
            value = actions[agent]
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or not 0 <= value < len(self.action_names):
                raise ValueError(f"Invalid action index for {agent}: {value!r}")
            index = int(value)
            name = self.action_names[index]
            menu = command_menu(self._state["players"][i])
            if name not in menu:
                raise ValueError(f"Masked action for {agent}: {name}")
            decision = menu[name]["decision"]
            decisions.append(None if decision is None else decision.model_dump())
            indices[agent] = index
        source_loops = [p["game_loop"] for p in self._state["players"]]
        try:
            if self._clock() - self._started >= self.wall_seconds:
                state = dict(self._state, dispatch_results=[])
                terminated, truncated, reason = False, True, "wall_time_limit"
                advanced = False
            else:
                state = self._duel.step({
                    "op": "step", "phase": "policy", "decisions": decisions,
                    "source_loops": source_loops,
                    "origins": ["rl_policy", "rl_policy"],
                    "request_ids": [f"{agent}_step{self._steps:05d}" for agent in AGENTS],
                })
                self._steps += 1
                self._validate_state(state)
                terminated, truncated, reason = self._ending(state)
                advanced = True
            rewards = {agent: 0.0 for agent in AGENTS}
            if terminated:
                winner = state["terminal"]["winner"]
                if winner is not None:
                    rewards = ({agent: 1.0 if winner == "agents" else -1.0 for agent in AGENTS}
                               if self.scenario == "cooperative" else
                               {agent: 1.0 if i + 1 == winner else -1.0 for i, agent in enumerate(AGENTS)})
            # A truncated state remains bootstrap-able: retain legal action
            # masks so a value/policy learner can evaluate its continuation.
            observations = self._observations(state, ended=terminated)
            infos = self._infos(state, reason, terminated=terminated, source_loops=source_loops)
            row = {
                "step": self._steps, "source_loops": source_loops,
                "observed_loops": [p["game_loop"] for p in state["players"]],
                "actions": {agent: {"index": indices[agent], "name": self.action_names[indices[agent]]} for agent in AGENTS},
                "rewards": rewards, "terminated": terminated, "truncated": truncated,
                "reason": reason, "native_step_called": advanced,
                "infos": infos,
            }
            with (self._episode_dir / "transitions.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            self._state, self._reason = state, reason
            for agent in AGENTS:
                self._returns[agent] += rewards[agent]
            if terminated or truncated:
                self.agents = ()
            return (observations, rewards,
                    {agent: terminated for agent in AGENTS},
                    {agent: truncated for agent in AGENTS}, infos)
        except Exception as exc:
            self._reason = f"environment_error: {type(exc).__name__}: {exc}"
            try:
                self.close()
            except Exception:
                pass
            raise

    def close(self):
        self.agents = ()
        if self._duel is None and (self._last_close is not None or self._episode_dir is None):
            return self._last_close
        duel, self._duel = self._duel, None
        summary = {"status": self._reason if self._reason != "running" else "closed_before_terminal",
                   "steps": self._steps, "returns": dict(self._returns), "seed": self._seed,
                   "wall_seconds": self._clock() - self._started,
                   "wall_budget_exceeded": self._clock() - self._started >= self.wall_seconds,
                   "outcome_scope": "Tactical roster elimination; native bases remain outside the result"}
        try:
            summary["worker_result"] = None if duel is None else duel.close()
        except Exception as exc:
            summary["cleanup_error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._last_close = summary
            (self._episode_dir / "rl_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-game", action="store_true")
    parser.add_argument("--scenario", choices=("duel", "cooperative"), default="duel")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "runs")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--game-seconds", type=float, default=30)
    parser.add_argument("--step-mul", type=int, default=8)
    parser.add_argument("--gap", type=float, default=8)
    parser.add_argument("--swap-sides", action="store_true")
    parser.add_argument("--layout", choices=("line", "stagger"), default="line")
    parser.add_argument("--health", choices=("full", "mixed"), default="full")
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--wall-seconds", type=float, default=180)
    parser.add_argument("--policy", choices=("focusfire", "random", "hold"), default="focusfire")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 4:
        parser.error("A smoke check supports 1–4 episodes; this is not a training launcher")
    env = DuelParallelEnv(args.output, game_seconds=args.game_seconds, step_mul=args.step_mul,
                          gap=args.gap, swap_sides=args.swap_sides, max_steps=args.max_steps,
                          layout=args.layout, health=args.health,
                          wall_seconds=args.wall_seconds, scenario=args.scenario)
    if not args.launch_game:
        print(json.dumps({"status": "preview_only", "actions": env.action_names,
                          "scenario": {"kind": env.scenario, "gap": env.gap, "layout": env.layout, "health": env.health,
                                       "swap_sides": env.swap_sides},
                          "observations": "Own native RGB, owned/visible-enemy unit slots, action mask, game loop",
                          "reward": "Sparse terminal +1/-1/0; truncation returns 0 with bootstrap discount 1",
                          "launch_location": "Linux SC2 container; use arena/run_rl_smoke.py from the host",
                          "policy_training": False}, indent=2))
        return
    if not sys.platform.startswith("linux") or not Path(os.environ.get("SC2PATH", "/missing")).is_dir():
        parser.error("Run --launch-game inside the Linux SC2 container with SC2PATH set")
    rng = np.random.default_rng(args.seed)
    with env:
        for episode in range(args.episodes):
            observations, _ = env.reset(seed=args.seed + episode)
            while env.agents:
                actions = {}
                for agent, obs in observations.items():
                    legal = np.flatnonzero(obs["action_mask"])
                    if len(legal) == 1 and legal[0] == env.action_names.index("CONTINUE"):
                        action = int(legal[0])
                    elif args.policy == "random":
                        action = int(rng.choice(legal))
                    elif args.policy == "hold":
                        action = env.action_names.index("HOLD")
                    else:
                        attacks = [(obs["units"][1, i, 1], i) for i in range(3)
                                   if obs["units"][1, i, 0] and f"ATTACK_e{i+1}" in env.action_names]
                        if attacks:
                            target = min(attacks)[1] + 1
                            action = env.action_names.index(f"ATTACK_e{target}")
                        else:
                            own = obs["units"][0]
                            x = float(own[own[:, 0] > 0, 2].mean())
                            action = env.action_names.index("MOVE_RIGHT" if x < .5 else "MOVE_LEFT")
                    actions[agent] = action
                observations, _, _, _, _ = env.step(actions)
            summary = env.close()
            print(json.dumps({"episode": episode, "output": str(env.episode_dir), **summary}), flush=True)


if __name__ == "__main__":
    main()
