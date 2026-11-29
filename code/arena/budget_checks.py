"""Offline checks for bounded decision-budget campaigns.

Imports are inert. State checks only read supplied records (and optional saved
frames); resource snapshots inspect system counters and explicitly named PIDs.
No helper starts a game, model, VM, or background monitor, or stops a process.
The fingerprint describes observed combat geometry and ownership, not SC2's
hidden state, random stream, or a guarantee of counterfactual trajectories.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
from typing import Any, Iterable, Mapping


GIB = 1024 ** 3
MIN_DISK_FREE_GIB = 8.0
_FIELDS = ("x", "y", "health", "health_max")


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return 0.0 if result == 0 else result


def _tag(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("Unit tags must be positive integers")
    try:
        result = int(value)
    except ValueError as exc:
        raise ValueError("Unit tags must be positive integers") from exc
    if result <= 0 or (isinstance(value, str) and str(result) != value):
        raise ValueError("Unit tags must be positive integers")
    return result


def _physical(unit: Mapping[str, Any], *, with_type: bool = True) -> dict:
    result = {name: _number(unit.get(name), name) for name in _FIELDS}
    if not 0 < result["health"] <= result["health_max"]:
        raise ValueError("Initial combat units must have valid positive health")
    if with_type:
        if unit.get("unit_type") != 48:
            raise ValueError("Initial combat roster must contain Marines (unit_type 48)")
        result["unit_type"] = 48
    return result


def _sort_units(units: Iterable[dict]) -> list[dict]:
    return sorted(units, key=lambda unit: tuple(unit[name] for name in _FIELDS))


def _rosters(setup: Mapping[str, Any]) -> tuple[list[set[int]], set[int]]:
    rosters = setup.get("rosters", [])
    if len(rosters) != 2:
        raise ValueError("Setup must identify two logical squads")
    raw = [[_tag(tag) for tag in roster] for roster in rosters]
    enemies_raw = [_tag(tag) for tag in setup.get("enemy_roster", [])]
    if [len(row) for row in raw] != [2, 1] or len(enemies_raw) != 3:
        raise ValueError("Initial roster must be 2+1 friendly Marines and 3 enemies")
    flattened = raw[0] + raw[1] + enemies_raw
    if len(set(flattened)) != 6:
        raise ValueError("Initial squad and enemy rosters must be disjoint")
    if setup.get("logical_controller_native_players") != [1, 1]:
        raise ValueError("Both logical squads must belong to native player 1")
    return [set(row) for row in raw], set(enemies_raw)


def canonical_initial_state(native_state: Mapping[str, Any], setup: Mapping[str, Any]) -> dict:
    """Canonicalize a visible_native_state using setup's actual squad rosters.

    Tags resolve ownership within this record, then disappear from the result.
    Logical squad identity, native owner, positions and health remain significant.
    Native bases, aliases, ordering, frame paths, seeds and clocks are excluded.
    No rounding hides small physical differences between intended matched cells.
    """
    if native_state.get("type") != "visible_native_state":
        raise ValueError("Expected a visible_native_state record")
    if native_state.get("roster_initialized") is not True:
        raise ValueError("Native combat roster was not initialized")
    squads, enemies = _rosters(setup)
    roster = squads[0] | squads[1] | enemies
    units = native_state.get("units", [])
    by_tag = {_tag(unit["tag"]): unit for unit in units}
    if len(by_tag) != len(units):
        raise ValueError("Native state contains duplicate tags")
    if not roster <= by_tag.keys():
        raise ValueError("Initial combat roster is not fully visible")
    if native_state.get("confirmed_dead_enemies"):
        raise ValueError("Initial state already has confirmed enemy deaths")
    for tag, unit in by_tag.items():
        if unit.get("display_type") != 1:
            raise ValueError("Native visible-state record contains a non-visible unit")
        if tag not in roster:
            if unit.get("unit_type") != 18 and _number(unit.get("health"), "health") > 0:
                raise ValueError("Unexpected living non-roster unit in initial combat")
            continue
        expected_owner = 2 if tag in enemies else 1
        if unit.get("owner") != expected_owner:
            raise ValueError("Native ownership disagrees with the declared combat roster")
    return {
        "schema_version": 1,
        "squads": [{"logical_controller_id": i + 1, "native_owner": 1,
                    "units": _sort_units(_physical(by_tag[tag]) for tag in squad)}
                   for i, squad in enumerate(squads)],
        "enemies": {"native_owner": 2,
                    "units": _sort_units(_physical(by_tag[tag]) for tag in enemies)},
    }


def _digest(canonical: Mapping[str, Any]) -> str:
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def initial_state_fingerprint(native_state: Mapping[str, Any], setup: Mapping[str, Any]) -> str:
    return _digest(canonical_initial_state(native_state, setup))


def _frame_check(player: Mapping[str, Any], frame_dir: Path | None) -> dict:
    name, digest = player.get("frame"), player.get("frame_sha256")
    if not isinstance(name, str) or not name:
        raise ValueError("Saved observation frame path is missing")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Saved observation frame SHA-256 is missing or invalid")
    result = {"file": name, "sha256": digest, "file_verified": False}
    if frame_dir is not None:
        root = frame_dir.resolve()
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Frame path escapes the supplied frame directory")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Saved observation frame hash mismatch")
        if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
            raise ValueError("Saved observation is not a PNG with an IHDR")
        width, height = struct.unpack(">II", data[16:24])
        if (width, height) != (640, 480):
            raise ValueError("Expected a 640 x 480 native observation frame")
        result.update(file_verified=True, width=width, height=height)
    return result


def check_initial_state(events: Iterable[Mapping[str, Any]], frame_dir: str | Path | None = None) -> dict:
    """Check the first policy state against its setup and native capture.

    Frame verification checks saved bytes, hash and dimensions, not visual object
    detection. Camera coverage is a geometric check for the worker's 32-wide view.
    Missing startup records fail closed and remain reportable campaign attempts.
    """
    result = {"ok": False, "errors": [], "fingerprint": None, "canonical": None,
              "camera": None, "frames": []}
    try:
        rows = list(events)
        state_index = next(i for i, row in enumerate(rows) if row.get("type") == "state")
        state = rows[state_index]
        if state.get("index") != 0 or state.get("terminal") is not None:
            raise ValueError("Expected a nonterminal initial policy state with index 0")
        setup = next(row for row in reversed(rows[:state_index]) if row.get("type") == "setup")
        native = next(row for row in reversed(rows[:state_index])
                      if row.get("type") == "visible_native_state"
                      and row.get("phase") == "initial_visibility")
        canonical = canonical_initial_state(native, setup)
        squads, enemies = _rosters(setup)
        if setup.get("fog_disabled") is not False:
            raise ValueError("Initial setup must preserve fog of war")
        if setup.get("enemy_action_commands_sent") != 0:
            raise ValueError("Native opponent must not receive experimenter commands")
        players = state.get("players", [])
        if len(players) != 2:
            raise ValueError("Expected exactly two logical-controller observations")
        by_controller = {player.get("logical_controller_id"): player for player in players}
        if set(by_controller) != {1, 2}:
            raise ValueError("Initial observations must identify logical controllers 1 and 2")
        native_units = {_tag(unit["tag"]): unit for unit in native["units"]}
        cameras, bounds = [], []
        for controller in (1, 2):
            player = by_controller[controller]
            metadata = player.get("metadata", {})
            if (player.get("native_player_id") != 1 or metadata.get("native_player_id") != 1
                    or metadata.get("player_id") != controller):
                raise ValueError("Policy observation has inconsistent controller ownership")
            if metadata.get("fog_disabled") is not False:
                raise ValueError("Policy observation must preserve fog of war")
            if player.get("game_loop") != native.get("game_loop") or setup.get("start_loop") != native.get("game_loop"):
                raise ValueError("Initial setup, native capture and policy state use different loops")
            if player.get("dead_tags") or player.get("outcome") is not None:
                raise ValueError("Initial policy observation contains death or outcome records")
            units = player.get("units", [])
            view = {_tag(unit["tag"]): unit for unit in units}
            if len(view) != len(units):
                raise ValueError("Policy observation contains duplicate unit tags")
            if set(view) != squads[controller - 1] | enemies:
                raise ValueError("Policy observation must expose its own squad and all three enemies")
            aliases = [unit.get("id") for unit in units]
            if any(not isinstance(alias, str) or not alias for alias in aliases) or len(set(aliases)) != len(aliases):
                raise ValueError("Policy unit aliases must be present and unique within a view")
            for tag, unit in view.items():
                side = "enemy" if tag in enemies else "friendly"
                if unit.get("side") != side:
                    raise ValueError("Policy observation mislabels command ownership")
                if _physical(unit, with_type=False) != _physical(native_units[tag], with_type=False):
                    raise ValueError("Policy observation differs from captured native unit state")
            allies = metadata.get("allied_units", [])
            if any(ally.get("commandable") is not False for ally in allies):
                raise ValueError("Other squad units must be explicitly non-commandable")
            expected_allies = _sort_units(_physical(native_units[tag], with_type=False)
                                         for tag in squads[2 - controller])
            if _sort_units(_physical(ally, with_type=False) for ally in allies) != expected_allies:
                raise ValueError("Allied-unit observations disagree with the other squad")
            camera = metadata.get("camera_world", [])
            if len(camera) != 2 or metadata.get("camera_mode") not in ("fixed", "follow-combat"):
                raise ValueError("Initial camera metadata is missing or invalid")
            if metadata.get("camera_mode") != setup.get("camera_mode"):
                raise ValueError("Initial camera mode disagrees with setup")
            cameras.append([_number(value, "camera coordinate") for value in camera])
            area = player.get("bounds", [])
            if len(area) != 4:
                raise ValueError("Observation bounds must contain four coordinates")
            area = [_number(value, "bound") for value in area]
            if not (area[0] < area[2] and area[1] < area[3]):
                raise ValueError("Observation bounds are invalid")
            bounds.append(area)
            result["frames"].append(_frame_check(player, Path(frame_dir) if frame_dir is not None else None))
        if cameras[0] != cameras[1] or bounds[0] != bounds[1]:
            raise ValueError("Shared native observations disagree on camera or bounds")
        if result["frames"][0]["sha256"] != result["frames"][1]["sha256"]:
            raise ValueError("Logical squads must receive the same shared-camera image")
        cx, cy = cameras[0]
        area = bounds[0]
        if not (area[0] <= cx < area[2] and area[1] <= cy < area[3]):
            raise ValueError("Initial camera is outside playable bounds")
        for tag in squads[0] | squads[1] | enemies:
            unit = native_units[tag]
            if not (area[0] <= unit["x"] < area[2] and area[1] <= unit["y"] < area[3]):
                raise ValueError("Initial combat unit lies outside playable bounds")
            if abs(unit["x"] - cx) > 16 or abs(unit["y"] - cy) > 12:
                raise ValueError("Initial combat unit lies outside the nominal native camera viewport")
        result.update(ok=True, canonical=canonical, fingerprint=_digest(canonical),
                      camera={"mode": setup["camera_mode"], "center_world": cameras[0],
                              "width_world": 32, "height_world": 24,
                              "coverage": "Geometric center coverage; not pixel-level unit detection"})
    except StopIteration:
        result["errors"].append("Missing initial setup, native visibility capture, or policy state")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        result["errors"].append(str(exc))
    return result


def check_panel_initial_states(records: Iterable[Mapping[str, Any]], expected_arms: Iterable[str] | None = None) -> dict:
    """Check arm matching and physical duplicates between contexts within a panel."""
    groups: dict[tuple[str, str], list] = defaultdict(list)
    result = {"ok": False, "errors": [], "mismatched_contexts": [],
              "duplicate_contexts": [], "duplicate_cells": [], "contexts": 0}
    for row in records:
        if any(not isinstance(row.get(key), str) or not row[key]
               for key in ("panel_id", "context_id", "arm")):
            result["errors"].append("Each panel record requires panel_id, context_id and arm strings")
            continue
        if not isinstance(row.get("fingerprint"), str) or not re.fullmatch(r"[0-9a-f]{64}", row["fingerprint"]):
            result["errors"].append(f"Missing valid initial fingerprint for {row['context_id']}/{row['arm']}")
            continue
        groups[(row["panel_id"], row["context_id"])].append(row)
    physical: dict[tuple[str, str], set] = defaultdict(set)
    expected = set(expected_arms) if expected_arms is not None else None
    for (panel, context), rows in groups.items():
        fingerprints = {row["fingerprint"] for row in rows}
        arm_counts = Counter(row["arm"] for row in rows)
        if len(fingerprints) != 1:
            result["mismatched_contexts"].append({"panel_id": panel, "context_id": context,
                                                   "fingerprints": sorted(fingerprints)})
        for arm, count in arm_counts.items():
            if count > 1:
                result["duplicate_cells"].append({"panel_id": panel, "context_id": context,
                                                  "arm": arm, "count": count})
        if expected is not None and set(arm_counts) != expected:
            result["errors"].append(f"Arm coverage mismatch for {panel}/{context}")
        for fingerprint in fingerprints:
            physical[(panel, fingerprint)].add(context)
    for (panel, fingerprint), contexts in physical.items():
        if len(contexts) > 1:
            result["duplicate_contexts"].append({"panel_id": panel, "fingerprint": fingerprint,
                                                 "context_ids": sorted(contexts)})
    result["contexts"] = len(groups)
    if not groups:
        result["errors"].append("No valid initial states supplied")
    result["ok"] = not any(result[key] for key in ("errors", "mismatched_contexts", "duplicate_contexts", "duplicate_cells"))
    return result


def _read_command(argv: list[str]) -> str:
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=5, check=True)
    return completed.stdout.strip()


def _memory_snapshot(system: str) -> dict:
    result = {"total_bytes": None, "available_bytes": None, "available_kind": None,
              "swap_total_bytes": None, "swap_used_bytes": None}
    if system == "Linux":
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            values[key] = int(value.split()[0]) * 1024
        result.update(total_bytes=values["MemTotal"], available_bytes=values.get("MemAvailable"),
                      available_kind="Linux MemAvailable", swap_total_bytes=values["SwapTotal"],
                      swap_used_bytes=values["SwapTotal"] - values["SwapFree"])
    elif system == "Darwin":
        result["total_bytes"] = int(_read_command(["sysctl", "-n", "hw.memsize"]))
        vm = _read_command(["vm_stat"])
        page_size = re.search(r"page size of (\d+) bytes", vm)
        if page_size:
            values = {key.strip(): int(value) for key, value in
                      re.findall(r"^([^:\n]+):\s+(\d+)\.", vm, re.MULTILINE)}
            result["available_bytes"] = (values.get("Pages free", 0) + values.get("Pages inactive", 0)) * int(page_size[1])
            result["available_kind"] = "macOS free + inactive pages; not pressure or guaranteed allocatable memory"
        swap = _read_command(["sysctl", "-n", "vm.swapusage"])
        scales = {"K": 1024, "M": 1024 ** 2, "G": GIB, "T": 1024 ** 4}
        for key, field in (("total", "swap_total_bytes"), ("used", "swap_used_bytes")):
            match = re.search(rf"\b{key}\s*=\s*([\d.]+)([KMGT])", swap)
            if match:
                result[field] = int(float(match[1]) * scales[match[2]])
    return result


def resource_snapshot(output_dir: str | Path, owned_pids: Iterable[int] = ()) -> dict:
    """Read resource counters, current PID and caller-declared invocation PIDs.

    Process arguments, environment and unrelated process inventories are never
    requested. PID ownership is declared by the caller; this does not establish
    process identity or confer permission to terminate anything.
    """
    pids = {os.getpid()}
    for pid in owned_pids:
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            raise ValueError("owned_pids must contain positive integer process IDs")
        pids.add(pid)
    system = platform.system()
    result = {"schema_version": 1, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "platform": {"system": system, "release": platform.release(), "machine": platform.machine()},
              "ram": None, "swap": None, "load_average": None, "disk": None,
              "processes": [], "errors": [], "process_scope": "Current PID and caller-declared invocation-owned PIDs only"}
    try:
        memory = _memory_snapshot(system)
        result["ram"] = {key: memory[key] for key in ("total_bytes", "available_bytes", "available_kind")}
        result["swap"] = {"total_bytes": memory["swap_total_bytes"], "used_bytes": memory["swap_used_bytes"]}
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        result["errors"].append(f"Memory counters unavailable: {type(exc).__name__}")
    try:
        result["load_average"] = list(os.getloadavg())
    except (AttributeError, OSError):
        result["errors"].append("Load average unavailable")
    path = Path(output_dir).resolve()
    # Snapshotting a planned run directory must not create it.
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        disk = shutil.disk_usage(path)
        result["disk"] = {"path": str(path), "total_bytes": disk.total, "used_bytes": disk.used, "free_bytes": disk.free}
    except OSError as exc:
        result["errors"].append(f"Disk counters unavailable: {type(exc).__name__}")
    try:
        output = _read_command(["ps", "-p", ",".join(map(str, sorted(pids))),
                                "-o", "pid=,ppid=,rss=,pcpu=,etime="])
        found = set()
        for line in output.splitlines():
            pid, parent, rss, cpu, elapsed = line.split()
            pid = int(pid)
            if pid not in pids:
                raise ValueError("Unexpected PID in selected process snapshot")
            result["processes"].append({"pid": pid, "parent_pid": int(parent), "rss_bytes": int(rss) * 1024,
                                        "cpu_percent": float(cpu), "elapsed": elapsed,
                                        "present": True, "current_process": pid == os.getpid()})
            found.add(pid)
        result["processes"].extend({"pid": pid, "present": False, "current_process": pid == os.getpid()}
                                   for pid in sorted(pids - found))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        result["errors"].append(f"Selected process counters unavailable: {type(exc).__name__}")
    return result


def resource_guard(snapshot: Mapping[str, Any], min_disk_free_gib: float = MIN_DISK_FREE_GIB,
                   *, baseline_swap_used_bytes: int | None = None,
                   max_swap_growth_gib: float | None = None,
                   min_available_ram_gib: float | None = None) -> dict:
    """Evaluate resource limits without launching or stopping any process.

    The disk reserve cannot be weakened below 8 GiB. Optional memory thresholds
    fail closed if unavailable. A caller must choose these before assessment.
    """
    reserve = _number(min_disk_free_gib, "disk reserve")
    if reserve < MIN_DISK_FREE_GIB:
        raise ValueError("Disk reserve must be at least 8 GiB")
    errors = []
    disk = snapshot.get("disk") or {}
    free = disk.get("free_bytes")
    if not isinstance(free, (int, float)) or isinstance(free, bool) or not math.isfinite(free):
        errors.append("Disk free space unavailable")
    elif free < reserve * GIB:
        errors.append("Disk free space is below the reserved minimum")
    limits = {"min_disk_free_bytes": reserve * GIB}
    if min_available_ram_gib is not None:
        minimum = _number(min_available_ram_gib, "RAM minimum")
        if minimum < 0:
            raise ValueError("RAM minimum cannot be negative")
        available = (snapshot.get("ram") or {}).get("available_bytes")
        limits["min_available_ram_bytes"] = minimum * GIB
        if not isinstance(available, (int, float)) or isinstance(available, bool) or not math.isfinite(available):
            errors.append("Available RAM counter unavailable")
        elif available < minimum * GIB:
            errors.append("Available RAM is below the declared minimum")
    if max_swap_growth_gib is not None:
        maximum = _number(max_swap_growth_gib, "swap growth maximum")
        baseline = _number(baseline_swap_used_bytes, "baseline swap used bytes")
        if maximum < 0 or baseline < 0:
            raise ValueError("Swap thresholds cannot be negative")
        used = (snapshot.get("swap") or {}).get("used_bytes")
        limits.update(max_swap_growth_bytes=maximum * GIB, baseline_swap_used_bytes=baseline)
        if not isinstance(used, (int, float)) or isinstance(used, bool) or not math.isfinite(used):
            errors.append("Swap usage counter unavailable")
        elif used - baseline > maximum * GIB:
            errors.append("Swap usage growth exceeds the declared maximum")
    return {"ok": not errors, "errors": errors, "limits": limits, "action": "Report only; caller decides whether to continue"}
