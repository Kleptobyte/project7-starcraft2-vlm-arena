"""Running-clock cooperative worker: revalidate and deduplicate on the current frame."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from google.protobuf.json_format import MessageToDict
from absl import flags
from pysc2 import maps
from pysc2.env import sc2_env
from s2clientprotocol import sc2api_pb2 as sc, raw_pb2 as raw, common_pb2 as common, debug_pb2 as debug

try:
    from .cooperative_worker import Cooperative, emit
    from .contracts import Decision
    from .persistent_executor import filter_decision
    from .live_map import build_map, fixture_script
except ImportError:  # Native container runs the frozen source as a script.
    from cooperative_worker import Cooperative, emit
    from contracts import Decision
    from persistent_executor import filter_decision
    from live_map import build_map, fixture_script


class LiveWorker(Cooperative):
    def open(self):
        if not flags.FLAGS.is_parsed(): flags.FLAGS(['arena-live'],known_only=True)
        original=(Path(os.environ['SC2PATH'])/'Maps/Melee/Flat64.SC2Map').read_bytes()
        script=fixture_script(self.seed,self.gap,self.swap_sides,self.layout)
        image=build_map(original,script); fingerprint=hashlib.sha256(image).hexdigest()
        m=maps.get('Flat64'); m.filename='Flat64Live_'+fingerprint[:16]; m.data=lambda _:image
        (self.out/'fixture.galaxy').write_text(script)
        (self.out/'map.json').write_text(json.dumps({'base_sha256':hashlib.sha256(original).hexdigest(),
            'derived_sha256':fingerprint,'addition_sha256':hashlib.sha256(script.encode()).hexdigest(),
            'changed_member':'MapScript.galaxy','member_contents_verified':True})+'\n')
        interface=sc.InterfaceOptions(raw=True,score=True); interface.render.resolution.x=640; interface.render.resolution.y=480
        interface.render.minimap_resolution.x=interface.render.minimap_resolution.y=128; interface.render.width=32
        self.open_native(map_name=m,players=[sc2_env.Agent(sc2_env.Race.terran,'Allied Squads'),
                         sc2_env.Bot(sc2_env.Race.terran,sc2_env.Difficulty.easy,sc2_env.BotBuild.rush)],
                         agent_interface_format=[interface],version='4.10.0',realtime=True,visualize=False,
                         disable_fog=False,step_mul=16,score_index=-1,random_seed=self.seed,game_steps_per_episode=1500)
        self.capture_events('reset'); info=self.env._game_info[0]; c=self.controller(0)
        if len(self.responses)!=1 or self.responses[0].observation.player_common.player_id!=1 or not any(
                p.player_id==2 and p.type==sc.Computer and p.difficulty==sc.Easy for p in info.player_info):
            raise RuntimeError('Incorrect native participant or opponent')
        area=info.start_raw.playable_area; self.bounds=(area.p0.x,area.p0.y,area.p1.x,area.p1.y)
        self.center=((area.p0.x+area.p1.x)/2,(area.p0.y+area.p1.y)/2)
        if self.center!=(44.,42.): raise ValueError('Unexpected Flat64 center')
        self._refresh('before_setup'); ob=self.responses[0].observation
        workers=[u.tag for u in ob.raw_data.units if u.owner==1 and u.unit_type==45]
        if not workers or ob.player_common.vespene!=0: raise ValueError('Camera or workers not ready before spawn')
        c.debug([debug.DebugCommand(kill_unit=debug.DebugKillUnit(tag=workers))])
        c.act(sc.Action(action_raw=raw.ActionRaw(camera_move=raw.ActionRawCameraMove(center_world_space=common.Point(x=44,y=42)))))
        target=56
        for _ in range(90):
            response=c.observe(disable_fog=False,target_game_loop=target); self.responses=[response]; ob=response.observation
            self._capture(response,'waiting_for_spawn'); target=ob.game_loop+1
            if ob.player_common.vespene==7 and all(sum(u.owner==owner and u.unit_type==48 and u.display_type==raw.Visible and u.health>0 for u in ob.raw_data.units)==3 for owner in (1,2)): break
            if ob.game_loop>68: raise RuntimeError('Missing visible 3v3 roster within four loops of release')
        else: raise RuntimeError('Native spawn marker was not observed')
        groups=[sorted((u for u in ob.raw_data.units if u.owner==owner and u.unit_type==48 and u.display_type==raw.Visible and u.health>0),key=lambda u:u.pos.y) for owner in (1,2)]
        if [len(g) for g in groups]!=[3,3] or not 64<=ob.game_loop<=68: raise RuntimeError('Late release or missing six-unit roster')
        friends=[u.tag for u in groups[0]]; self.rosters=[set(friends[:2]),set(friends[2:])]
        self.enemy_roster={u.tag for u in groups[1]}; self.start_loop=ob.game_loop; self.started=time.monotonic()
        self._capture(response,'initial_visibility')
        self.log({'type':'setup','scenario':'cooperative_2_plus_1_vs_3','native_player_ids':[1,2],
                  'logical_controller_native_players':[1,1],'native_opponent':{'type':'Computer','difficulty':'Easy','build':'Rush'},
                  'initial_owned_units':[[{'spawn_slot':j,'tag':u.tag,'health':u.health,'x':u.pos.x,'y':u.pos.y} for j,u in enumerate(g)] for g in groups],
                  'rosters':[sorted(g) for g in self.rosters],'enemy_roster':sorted(self.enemy_roster),'seed':self.seed,
                  'gap':self.gap,'layout':self.layout,'health_profile':'mixed','swap_sides':self.swap_sides,
                  'start_loop':self.start_loop,'realtime':True,'map':'Flat64 with atomic spawn','camera_mode':'fixed',
                  'fog_disabled':False,'enemy_action_commands_sent':0,'fixture_sha256':fingerprint})
        return self.state()

    def prepare(self, index, value, view, source_loop, origin, request_id=None):
        actions, detail = super().prepare(index, value, view, source_loop, origin, request_id)
        friendly = {u.id for u in view.units if u.side == 'friendly' and u.health > 0}
        enemies = {u.id for u in view.units if u.side == 'enemy' and u.health > 0}
        intent = (value or {}).get('actions', [])
        detail['unavailable_actors'] = sorted({u for c in intent for u in c['unit_ids']} - friendly)
        detail['unavailable_targets'] = sorted({c['target_id'] for c in intent if c['action'] == 'ATTACK'} - enemies)
        if actions and not detail['validation_error']:
            validated = Decision.model_validate(detail['applied'])
            filtered, audit = filter_decision(validated, view.state_dict())
            detail['deduplicated_actors'] = audit['suppressed_actor_ids']
            if audit['suppressed_actors']:
                actions = self.compile(index, filtered, view) if filtered is not None else []
                detail['applied'] = filtered.model_dump() if filtered is not None else None
                if not actions:
                    detail['pre_dispatch_status'] = 'continued_without_command'
        detail['owned_command_tags'] = [list(a.action_raw.unit_command.unit_tags) for a in actions]
        detail['native_commands'] = [MessageToDict(a.action_raw.unit_command, preserving_proto_field_name=True) for a in actions]
        return actions, detail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--launch-game', action='store_true')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--gap', type=float, required=True)
    p.add_argument('--layout', choices=('line', 'stagger'), required=True)
    p.add_argument('--swap-sides', action='store_true')
    p.add_argument('--game-seconds', type=int, choices=range(1, 26), default=25)
    a = p.parse_args()
    if not a.launch_game:
        return
    game = LiveWorker(a.output, True, a.game_seconds, 16, a.seed, a.gap, a.swap_sides,
                      a.layout, 'mixed', False, camera_mode='fixed')
    try:
        emit(game.open())
        for line in sys.stdin:
            msg = json.loads(line)
            if msg['op'] == 'close':
                break
            if msg['op'] == 'observe':
                emit(game.observe_current())
            elif msg['op'] == 'dispatch_one':
                emit(game.dispatch_one(msg))
            else:
                raise ValueError('Only live observation, single-squad dispatch and close are supported')
    except Exception as exc:
        emit({'type': 'error', 'error': f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        emit({'type': 'closed', **game.close()})


if __name__ == '__main__':
    main()
