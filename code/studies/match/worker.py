"""Play one full Terran match against the built-in computer player; runs inside the container.

A commander sets one priority at a time. This worker carries the priority out:
it mines, places buildings, trains units and moves the army. The match ends when
the game engine reports a result.

stdout lines prefixed ARENA_JSON carry the state. With --commander stdin the
parent answers each state line with {"priority": NAME}.
"""
import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image
from absl import flags
from pysc2.env import sc2_env
from s2clientprotocol import common_pb2 as common
from s2clientprotocol import query_pb2 as query
from s2clientprotocol import raw_pb2 as raw
from s2clientprotocol import sc2api_pb2 as sc

CC, SCV, DEPOT, DEPOT_LOWERED, BARRACKS, MARINE = 18, 45, 19, 47, 21, 48
SMART, ATTACK, TRAIN_SCV, BUILD_DEPOT, BUILD_BARRACKS, TRAIN_MARINE = 1, 23, 524, 319, 321, 560
PRIORITIES = ('ECONOMY', 'BARRACKS', 'ARMY', 'ATTACK')
LIMITS = {'workers': 22, 'barracks': 5}
RESULTS = {1: 'victory', 2: 'defeat', 3: 'tie', 4: 'undecided'}


def emit(value):
    print('ARENA_JSON ' + json.dumps(value), flush=True)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def pos(unit):
    return (unit.pos.x, unit.pos.y)


def command(ability, tags, target=None, point=None):
    c = raw.ActionRawUnitCommand(ability_id=ability, unit_tags=tags, queue_command=False)
    if target is not None:
        c.target_unit_tag = target
    if point is not None:
        c.target_world_space_pos.CopyFrom(common.Point2D(x=point[0], y=point[1]))
    return sc.Action(action_raw=raw.ActionRaw(unit_command=c))


def script_priority(s, attack_at=None):
    """Reference commander: workers, then barracks, then Marines, then attack.

    With attack_at it chooses ATTACK from the first state with that many Marines and keeps it.
    """
    if attack_at is not None:
        if s['attacking'] or s['marines'] >= attack_at:
            return 'ATTACK'
        if s['workers'] < 16:
            return 'ECONOMY'
        return 'BARRACKS' if s['barracks'] + s['barracks_building'] < 5 and s['minerals'] >= 150 else 'ARMY'
    if s['attacking']:
        return 'ATTACK' if s['marines'] >= 10 else 'ARMY'
    if s['workers'] < 16:
        return 'ECONOMY'
    if s['barracks'] + s['barracks_building'] < 5 and s['minerals'] >= 150:
        return 'BARRACKS'
    return 'ATTACK' if s['marines'] >= 30 else 'ARMY'


class Match:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.output)
        self.out.mkdir(parents=True, exist_ok=True)
        self.priority = 'ECONOMY'
        self.attacking = False
        self.waypoint = 0
        self.last_army_order = -999
        self.last_build = -999
        self.lost = {'workers': 0, 'marines': 0, 'buildings': 0}
        self.kinds = {}
        self.enemy_seen = set()
        self.enemy_dead = 0
        self.frames = 0

    def open(self):
        if not flags.FLAGS.is_parsed():
            flags.FLAGS(['sc2-match'], known_only=True)
        interface = sc.InterfaceOptions(raw=True, score=True)
        interface.render.resolution.x, interface.render.resolution.y = 640, 480
        interface.render.minimap_resolution.x = interface.render.minimap_resolution.y = 128
        interface.render.width = 32
        self.env = sc2_env.SC2Env(
            map_name=self.a.map,
            players=[sc2_env.Agent(sc2_env.Race.terran, 'Commander'),
                     sc2_env.Bot(sc2_env.Race.terran, getattr(sc2_env.Difficulty, self.a.difficulty))],
            agent_interface_format=[interface], version='4.10.0', realtime=self.a.realtime, visualize=False,
            disable_fog=False, step_mul=self.a.step_mul, score_index=-1, random_seed=self.a.seed,
            game_steps_per_episode=int(self.a.game_minutes * 60 * 22.4))
        self.step = self.env.reset()[0]
        self.control = self.env._controllers[0]
        if self.a.realtime:
            # With a running clock, a request for a game loop after the match has ended gets no answer.
            # Ask for the current observation instead until the loop is reached or the match is over.
            observe = self.control.observe

            def poll(disable_fog=False, target_game_loop=0):
                while True:
                    obs = observe(disable_fog=disable_fog)
                    if obs.player_result or obs.observation.game_loop >= target_game_loop:
                        return obs
                    time.sleep(0.005)
            self.control.observe = poll
        info = self.env._game_info[0].start_raw
        units = self.obs.raw_data.units
        self.home = pos(next(u for u in units if u.alliance == raw.Self and u.unit_type == CC))
        self.enemy_home = min(((p.x, p.y) for p in info.start_locations), key=lambda p: -dist(p, self.home))
        fields = [pos(u) for u in units if u.mineral_contents > 0]
        near = [f for f in fields if dist(f, self.home) < 12]
        self.mineral_side = (sum(f[0] for f in near) / len(near), sum(f[1] for f in near) / len(near))
        toward = (self.enemy_home[0] - self.home[0], self.enemy_home[1] - self.home[1])
        norm = math.hypot(*toward)
        self.rally = (self.home[0] + 7 * toward[0] / norm, self.home[1] + 7 * toward[1] / norm)
        # Places to search after the enemy's start location: the mineral lines, farthest from home first.
        clusters = []
        for f in sorted(fields, key=lambda f: -dist(f, self.home)):
            if all(dist(f, c) > 12 for c in clusters):
                clusters.append(f)
        self.search = [self.enemy_home] + [c for c in clusters if dist(c, self.enemy_home) > 8]
        # Then a grid over the map, for buildings away from every mineral line.
        area = info.playable_area
        self.search += [(x, y) for x in range(area.p0.x + 6, area.p1.x, 12) for y in range(area.p0.y + 6, area.p1.y, 12)]

    @property
    def obs(self):
        return self.step.observation.observation

    def summary(self):
        o = self.obs
        mine = [u for u in o.raw_data.units if u.alliance == raw.Self]
        count = lambda t, done=None: sum(u.unit_type in t and (done is None or (u.build_progress >= 1) == done) for u in mine)
        enemies = [u for u in o.raw_data.units if u.alliance == raw.Enemy]
        p = o.player_common
        return {'game_seconds': round(o.game_loop / 22.4, 1), 'minerals': p.minerals,
                'supply_used': p.food_used, 'supply_cap': p.food_cap, 'workers': count((SCV,)),
                'marines': count((MARINE,)), 'barracks': count((BARRACKS,), True),
                'barracks_building': count((BARRACKS,), False), 'depots': count((DEPOT, DEPOT_LOWERED), True),
                'command_centers': count((CC,)), 'enemies_visible': len(enemies),
                'enemies_near_base': sum(dist(pos(u), self.home) < 18 for u in enemies),
                'enemy_units_destroyed': self.enemy_dead, 'lost': dict(self.lost),
                'attacking': self.attacking, 'priority': self.priority}

    def place(self, ability, spacing):
        """First free building spot around the Command Center, away from the mineral line."""
        away = (self.home[0] - self.mineral_side[0], self.home[1] - self.mineral_side[1])
        spots = []
        for dx in range(-15, 16, spacing):
            for dy in range(-15, 16, spacing):
                p = (self.home[0] + dx, self.home[1] + dy)
                d = dist(p, self.home)
                if 5 <= d <= 16 and dist(p, self.mineral_side) > 9 and (dx * away[0] + dy * away[1] > -20):
                    spots.append(p)
        spots.sort(key=lambda p: dist(p, self.home))
        reply = self.control.query(query.RequestQuery(placements=[query.RequestQueryBuildingPlacement(
            ability_id=ability, target_pos=common.Point2D(x=p[0], y=p[1])) for p in spots]))
        return next((p for p, r in zip(spots, reply.placements) if r.result == 1), None)

    def orders(self):
        """The unit commands for this step under the current priority."""
        o = self.obs
        loop = o.game_loop
        units = o.raw_data.units
        mine = [u for u in units if u.alliance == raw.Self]
        enemies = [u for u in units if u.alliance == raw.Enemy]
        for u in mine:
            self.kinds[u.tag] = u.unit_type
        for u in enemies:
            self.enemy_seen.add(u.tag)
        for tag in o.raw_data.event.dead_units:
            kind = self.kinds.pop(tag, None)
            if kind is not None:
                self.lost['workers' if kind == SCV else 'marines' if kind == MARINE else 'buildings'] += 1
            elif tag in self.enemy_seen:
                self.enemy_seen.discard(tag)
                self.enemy_dead += 1
        workers = [u for u in mine if u.unit_type == SCV]
        marines = [u for u in mine if u.unit_type == MARINE]
        centers = [u for u in mine if u.unit_type == CC]
        barracks = [u for u in mine if u.unit_type == BARRACKS]
        depots = [u for u in mine if u.unit_type in (DEPOT, DEPOT_LOWERED)]
        minerals = o.player_common.minerals
        free = o.player_common.food_cap - o.player_common.food_used
        actions = []
        fields = [u for u in units if u.mineral_contents > 0 and dist(pos(u), self.home) < 12]
        idle = [w for w in workers if not w.orders]
        if idle and fields and centers:
            for w in idle:
                actions.append(command(SMART, [w.tag], target=min(fields, key=lambda f: dist(pos(f), pos(w))).tag))
        # A worker on its way to a building site blocks the next order; one that has started building does not.
        builders = sum(order.ability_id in (BUILD_DEPOT, BUILD_BARRACKS) for w in workers for order in w.orders)
        building = builders > sum(u.build_progress < 1 for u in barracks + depots)
        gatherers = [w for w in workers if w.orders and w.orders[0].ability_id not in (BUILD_DEPOT, BUILD_BARRACKS)]

        def build(ability, cost, spacing):
            nonlocal minerals
            if building or minerals < cost or not gatherers or loop - self.last_build < 45:
                return
            spot = self.place(ability, spacing)
            if spot:
                worker = min(gatherers, key=lambda w: dist(pos(w), spot))
                actions.append(command(ability, [worker.tag], point=spot))
                minerals -= cost
                self.last_build = loop

        # Supply is kept ahead of need under every priority.
        if (free <= 2 + 2 * len(barracks) and o.player_common.food_cap < 200
                and not any(d.build_progress < 1 for d in depots)):
            build(BUILD_DEPOT, 100, 3)
        if self.priority == 'ECONOMY':
            for c in centers:
                if not c.orders and len(workers) < LIMITS['workers'] and minerals >= 50 and free > 0:
                    actions.append(command(TRAIN_SCV, [c.tag]))
                    minerals -= 50
        if self.priority == 'BARRACKS' and len(barracks) < LIMITS['barracks'] and any(d.build_progress >= 1 for d in depots):
            build(BUILD_BARRACKS, 150, 5)
        if self.priority in ('ARMY', 'ATTACK'):
            for b in barracks:
                if b.build_progress >= 1 and not b.orders and minerals >= 50 and free > 0:
                    actions.append(command(TRAIN_MARINE, [b.tag]))
                    minerals -= 50
                    free -= 1
        self.attacking = self.priority == 'ATTACK'
        if marines and loop - self.last_army_order >= 45:
            self.last_army_order = loop
            tags = [m.tag for m in marines]
            center = (sum(m.pos.x for m in marines) / len(marines), sum(m.pos.y for m in marines) / len(marines))
            raid = [e for e in enemies if dist(pos(e), self.home) < 18]
            if self.attacking:
                if enemies:
                    target = pos(min(enemies, key=lambda e: dist(pos(e), center)))
                else:
                    if dist(center, self.search[self.waypoint]) < 5:
                        self.waypoint = (self.waypoint + 1) % len(self.search)
                    target = self.search[self.waypoint]
                actions.append(command(ATTACK, tags, point=target))
            elif raid:
                actions.append(command(ATTACK, tags, point=pos(raid[0])))
            else:
                away = [m.tag for m in marines if dist(pos(m), self.rally) > 6 and not m.orders]
                if away:
                    actions.append(command(ATTACK, away, point=self.rally))
        return actions

    def frame(self, name):
        f = self.obs.render_data.map
        rgb = np.frombuffer(f.data, dtype=np.uint8).reshape(f.size.y, f.size.x, 3)
        Image.fromarray(rgb).save(self.out / name)

    def minimap(self, name):
        f = self.obs.render_data.minimap
        rgb = np.frombuffer(f.data, dtype=np.uint8).reshape(f.size.y, f.size.x, 3)
        Image.fromarray(rgb).save(self.out / name)

    def look(self):
        """Point the camera at the army while it attacks, otherwise at the base."""
        marines = [u for u in self.obs.raw_data.units if u.alliance == raw.Self and u.unit_type == MARINE]
        at = self.home
        if self.attacking and marines:
            at = (sum(m.pos.x for m in marines) / len(marines), sum(m.pos.y for m in marines) / len(marines))
        return sc.Action(action_raw=raw.ActionRaw(camera_move=raw.ActionRawCameraMove(
            center_world_space=common.Point(x=at[0], y=at[1]))))

    def play(self):
        inbox = queue.Queue()
        if self.a.commander == 'stdin':
            threading.Thread(target=lambda: [inbox.put(json.loads(line)) for line in sys.stdin], daemon=True).start()
        log = (self.out / 'states.jsonl').open('w')
        next_state = 0
        waiting = False
        result = None
        started = time.monotonic()
        while True:
            o = self.obs
            if o.game_loop >= next_state and not waiting:
                next_state = o.game_loop + int(self.a.decision_seconds * 22.4)
                s = self.summary()
                if self.a.commander == 'script':
                    self.priority = script_priority(s, self.a.attack_at)
                    s['priority'] = self.priority
                else:
                    self.frames += 1
                    s['frame'] = f'frame_{self.frames:04d}.png'
                    s['minimap'] = f'minimap_{self.frames:04d}.png'
                    self.frame(s['frame'])
                    self.minimap(s['minimap'])
                    waiting = True
                    emit({'type': 'state', **s})
                if self.a.commander == 'script' and self.a.frames:
                    self.frames += 1
                    self.frame(f'frame_{self.frames:04d}.png')
                log.write(json.dumps(s) + '\n')
                log.flush()
            while not inbox.empty():
                reply = inbox.get()
                waiting = False
                if reply.get('priority') in PRIORITIES:
                    self.priority = reply['priority']
                log.write(json.dumps({'reply': reply, 'game_seconds': round(o.game_loop / 22.4, 1)}) + '\n')
                # Without a running clock the game waits for each reply.
            if waiting and not self.a.realtime:
                reply = inbox.get()
                inbox.put(reply)
                continue
            actions = self.orders() + [self.look()]
            self.control.actions(sc.RequestAction(actions=actions))
            self.step = self.env.step([[]])[0]
            if self.a.clip:
                self.frame(f'clip_{self.obs.game_loop:06d}.png')
            raw_result = self.step.observation.player_result
            if raw_result or self.step.last():
                mine = next((r.result for r in raw_result if r.player_id == 1), 4)
                result = RESULTS.get(mine, 'undecided')
                break
        final = dict(self.summary(), type='result', result=result, wall_seconds=round(time.monotonic() - started, 1),
                     game_loops=self.obs.game_loop)
        try:
            (self.out / 'match.SC2Replay').write_bytes(self.control.save_replay())
        except Exception as exc:
            final['replay_error'] = str(exc)
        self.frame('final.png')
        (self.out / 'result.json').write_text(json.dumps(final, indent=1) + '\n')
        emit(final)
        self.env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--map', default='Simple64')
    p.add_argument('--difficulty', default='easy')
    p.add_argument('--commander', choices=['script', 'stdin'], default='script')
    p.add_argument('--realtime', action='store_true')
    p.add_argument('--frames', action='store_true', help='Save a frame at every decision of the script')
    p.add_argument('--clip', action='store_true', help='Save a frame after every step')
    p.add_argument('--attack-at', type=int, help='Script: choose ATTACK from this many Marines and keep it')
    p.add_argument('--decision-seconds', type=float, default=5)
    p.add_argument('--game-minutes', type=float, default=25)
    p.add_argument('--step-mul', type=int, default=8)
    p.add_argument('--seed', type=int, default=17)
    match = Match(p.parse_args())
    match.open()
    match.play()


if __name__ == '__main__':
    main()
