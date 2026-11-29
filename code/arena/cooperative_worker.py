"""Two disjoint squad controllers sharing one native player versus Computer/Easy.

Policy views share the native camera and team vision. Only ordinary, fog-enabled
observations are used. Enemy elimination requires confirmed deaths of the whole
initial visible roster; disappearance is never death. This is a bounded task, not a full
melee game or two independently sensing allied native players.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
import random
import sys
import time

import numpy as np
from PIL import Image
from absl import flags
from google.protobuf.json_format import MessageToDict
from pysc2.env import sc2_env
from s2clientprotocol import common_pb2 as common, debug_pb2 as debug, error_pb2 as error
from s2clientprotocol import raw_pb2 as raw, sc2api_pb2 as sc

try:
    from .contracts import Observation, Unit
except ImportError:
    from contracts import Observation, Unit
try:
    from .worker import Duel, emit
except ImportError:
    from worker import Duel, emit


class Cooperative(Duel):
    def __init__(self, *args, camera_mode='fixed', **kwargs):
        super().__init__(*args, **kwargs)
        if camera_mode not in ('fixed', 'follow-combat'):
            raise ValueError('Unknown camera mode')
        self.camera_mode = camera_mode
        if not 6<=self.gap<=8:
            raise ValueError('Cooperative gap must be between 6 and 8 for visible roster initialization')
        self.enemy_roster = set()
        self.dead_enemies = set()

    def controller(self, index):
        if index not in (0, 1):
            raise ValueError('Unknown logical controller')
        return self.env._controllers[0]

    def retreat_direction(self, index):
        return 1 if self.swap_sides else -1

    def _capture(self, response, label):
        dead = set(response.observation.raw_data.event.dead_units)
        dead.update(u.tag for u in response.observation.raw_data.units
                    if u.display_type==raw.Visible and u.health<=0)
        for i in range(2):
            self.dead_own[i].update(dead & self.rosters[i])
        self.dead_enemies.update(dead & self.enemy_roster)
        self.log({'type':'native_events', 'phase':label,
                  'players':[{'player_id':1, 'native_player_id':1,
                    'logical_controller_ids':[1,2],
                    'game_loop':response.observation.game_loop,
                    'dead_tags':sorted(dead),
                    'executed_action_loops':[a.game_loop for a in response.actions],
                    'observed_actions':[MessageToDict(a,preserving_proto_field_name=True)
                                        for a in response.actions],
                    'action_errors':[{'unit_tag':e.unit_tag,'ability_id':e.ability_id,'result':e.result}
                                     for e in response.action_errors]}]})
        visible_units=[{'tag':u.tag,'owner':u.owner,'unit_type':u.unit_type,
            'health':float(u.health),'health_max':float(u.health_max),
            'x':float(u.pos.x),'y':float(u.pos.y),'display_type':u.display_type,
            'orders':[{'ability_id':order.ability_id,'target_unit_tag':order.target_unit_tag,
                       'target_x':order.target_world_space_pos.x,'target_y':order.target_world_space_pos.y}
                      for order in u.orders]}
            for u in response.observation.raw_data.units
            if u.owner in (1,2) and u.display_type==raw.Visible]
        all_roster=self.rosters[0]|self.rosters[1]|self.enemy_roster
        nonroster=[u for u in visible_units if u['tag'] not in all_roster]
        self.log({'type':'visible_native_state','phase':label,
            'game_loop':response.observation.game_loop,'scope':'Ordinary currently visible units only',
            'units':visible_units,'nonroster_units':nonroster,
            'roster_initialized':bool(self.enemy_roster),
            'confirmed_dead_enemies':sorted(self.dead_enemies)})
        # Native Command Centers preserve melee lifecycle. Any other extra
        # visible unit could change combat capacity or distract targeting.
        if self.enemy_roster and any(u['unit_type']!=18 and u['health']>0 for u in nonroster):
            raise RuntimeError('Unexpected non-roster unit entered the bounded cooperative scenario')

    def capture_events(self, label):
        for response in self.responses:
            self._capture(response, label)

    def _refresh(self, label):
        self.follow_camera(label)
        normal=self.controller(0).observe(disable_fog=False)
        self._capture(normal,label)
        self.responses=[normal]

    def follow_camera(self, label):
        """Center visible combat rosters without advancing time or issuing unit orders."""
        if self.camera_mode == 'fixed' or not self.enemy_roster or not self.responses:
            return
        roster = self.rosters[0] | self.rosters[1] | self.enemy_roster
        units = [u for u in self.responses[0].observation.raw_data.units
                 if u.tag in roster and u.health > 0 and u.display_type == raw.Visible]
        if not units:
            return
        x = (min(u.pos.x for u in units) + max(u.pos.x for u in units)) / 2
        y = (min(u.pos.y for u in units) + max(u.pos.y for u in units)) / 2
        action = sc.Action(action_raw=raw.ActionRaw(camera_move=raw.ActionRawCameraMove(
            center_world_space=common.Point(x=x, y=y))))
        reply = self.controller(0).actions(sc.RequestAction(actions=[action]))
        self.log({'type': 'camera_move', 'phase': label, 'mode': self.camera_mode,
                  'source_loop': self.responses[0].observation.game_loop,
                  'requested_center_world': [x, y], 'visible_roster_tags': sorted(u.tag for u in units),
                  'engine_action_results': list(reply.result), 'extra_game_steps': 0})
        if list(reply.result) != [error.Success]:
            raise RuntimeError('Native camera move was rejected')

    def open(self):
        if not flags.FLAGS.is_parsed():
            flags.FLAGS(['sc2-cooperative'], known_only=True)
        interface = sc.InterfaceOptions(raw=True, score=True)
        interface.render.resolution.x,interface.render.resolution.y = 640,480
        interface.render.minimap_resolution.x = interface.render.minimap_resolution.y = 128
        interface.render.width = 32
        self.open_native(map_name='Flat64',
            players=[sc2_env.Agent(sc2_env.Race.terran,'Allied Squads'),
                     sc2_env.Bot(sc2_env.Race.terran,sc2_env.Difficulty.easy,
                                 sc2_env.BotBuild.rush)],
            agent_interface_format=[interface],version='4.10.0',
            realtime=self.realtime,visualize=False,disable_fog=False,
            step_mul=self.step_mul,score_index=-1,random_seed=self.seed,
            game_steps_per_episode=int((self.game_seconds+30)*22.4))
        self.capture_events('reset')
        if len(self.responses)!=1 or self.responses[0].observation.player_common.player_id!=1:
            raise RuntimeError('Expected one native participant with player ID 1')
        info = self.env._game_info[0]
        opponents = [p for p in info.player_info if p.player_id==2]
        if len(opponents)!=1 or opponents[0].type!=sc.Computer or opponents[0].difficulty!=sc.Easy:
            raise RuntimeError('Native opponent is not Computer/Easy')
        area = info.start_raw.playable_area
        self.bounds = (area.p0.x,area.p0.y,area.p1.x,area.p1.y)
        self.center = ((area.p0.x+area.p1.x)/2,(area.p0.y+area.p1.y)/2)
        self._refresh('before_setup')
        workers = [u.tag for u in self.responses[0].observation.raw_data.units
                   if u.owner==1 and u.alliance==raw.Self and u.unit_type==45]
        setup = [debug.DebugCommand(kill_unit=debug.DebugKillUnit(tag=workers))] if workers else []
        for owner,dx in ((1,-self.gap/2),(2,self.gap/2)):
            if self.swap_sides:dx=-dx
            for j,dy in enumerate((-1.5,0,1.5)):
                stagger=(j-1)*(1 if dx<0 else -1) if self.layout=='stagger' else 0
                setup.append(debug.DebugCommand(create_unit=debug.DebugCreateUnit(unit_type=48,
                    owner=owner,pos=common.Point2D(x=self.center[0]+dx+stagger,y=self.center[1]+dy),quantity=1)))
        self.controller(0).debug(setup)
        camera=sc.Action(action_raw=raw.ActionRaw(camera_move=raw.ActionRawCameraMove(
            center_world_space=common.Point(x=self.center[0],y=self.center[1]))))
        all_rosters = [set(),set()]
        for attempt in range(8):
            self.responses=[t.observation for t in self.env.step([[camera]],step_mul=1)]
            self.capture_events('setup_step')
            self._refresh('setup')
            all_rosters=[{u.tag for u in self.responses[0].observation.raw_data.units
                          if u.owner==owner and u.unit_type==48 and u.health>0
                          and u.display_type==raw.Visible} for owner in (1,2)]
            if list(map(len,all_rosters))==[3,3]:break
        if list(map(len,all_rosters))!=[3,3]:
            raise RuntimeError('Ordinary setup observation did not expose three visible Marines per native side')
        # Fixed partition by spawn/tag order; role sizes are deliberately 2+1.
        friends=sorted(all_rosters[0])
        self.rosters=[set(friends[:2]),set(friends[2:])]
        self.enemy_roster=all_rosters[1]
        initial_health=[]
        for i,roster in enumerate(all_rosters):
            values=[45,30,15] if self.health=='mixed' else [45]*3
            random.Random(self.seed+i).shuffle(values)
            initial_health.append(dict(zip(sorted(roster),values)))
        if self.health=='mixed':
            self.controller(0).debug([debug.DebugCommand(unit_value=debug.DebugSetUnitValue(
                unit_value=debug.DebugSetUnitValue.Life,unit_tag=tag,value=value))
                for roster in initial_health for tag,value in roster.items()])
            for attempt in range(8):
                self.responses=[t.observation for t in self.env.step([[]],step_mul=1)]
                self.capture_events('health_step')
                self._refresh('health')
                actual=[{u.tag:u.health for u in self.responses[0].observation.raw_data.units
                         if u.tag in r and u.display_type==raw.Visible}
                        for r in all_rosters]
                self.log({'type':'setup_health_check','attempt':attempt,'actual':actual,'expected':initial_health})
                if actual==initial_health:break
        actual=[{u.tag:u.health for u in self.responses[0].observation.raw_data.units
                 if u.tag in r and u.display_type==raw.Visible}
                for r in all_rosters]
        if actual!=initial_health:
            raise RuntimeError('Initial Marine health differs from declared scenario')
        self._refresh('initial_visibility')
        visible_tags={u.tag for u in self.responses[0].observation.raw_data.units
                      if u.display_type==raw.Visible and u.health>0}
        if not (self.rosters[0]|self.rosters[1]|self.enemy_roster)<=visible_tags:
            raise RuntimeError('Every initial combat unit must be currently visible before policy control')
        self.log({'type':'setup_visibility_verification','fog_disabled':False,
                  'initial_combat_units_visible':True,'enemy_roster':sorted(self.enemy_roster)})
        self.start_loop=self.responses[0].observation.game_loop
        self.started=time.monotonic()
        self.log({'type':'setup','scenario':'cooperative_2_plus_1_vs_3',
            'native_player_ids':[1,2],'logical_controller_native_players':[1,1],
            'native_opponent':{'type':'Computer','difficulty':'Easy','build':'Rush'},
            'rosters':[sorted(r) for r in self.rosters],'enemy_roster':sorted(self.enemy_roster),
            'initial_owned_units':[[{'tag':u.tag,'health':u.health,'x':u.pos.x,'y':u.pos.y}
                for u in self.responses[0].observation.raw_data.units if u.tag in roster] for roster in all_rosters],
            'seed':self.seed,'gap':self.gap,'layout':self.layout,'health_profile':self.health,
            'swap_sides':self.swap_sides,'start_loop':self.start_loop,'realtime':self.realtime,
            'map':'Flat64','fog_disabled':False,'camera_mode':self.camera_mode,
            'policy_vision':'Shared native player camera and team visibility',
            'adjudication':'Initial visible enemy roster minus accumulated confirmed deaths; disappearance is not death',
            'enemy_remaining_scope':'Upper bound from roster minus confirmed deaths',
            'removed_workers':'Native player 1 SCVs only; Computer economy remains outside bounded task',
            'enemy_action_commands_sent':0,'native_bases_retained':True,
            'runtime':{'python':sys.version,'pysc2':version('pysc2'),'protobuf':version('protobuf'),'numpy':version('numpy')}})
        return self.state()

    def view(self,index,response):
        units=[]
        allies=[]
        for unit in sorted(response.observation.raw_data.units,key=lambda u:u.tag):
            if unit.display_type!=raw.Visible or unit.health<=0:continue
            if unit.tag in self.rosters[1-index] and unit.alliance==raw.Self:
                allies.append({'id':'a'+str(sorted(self.rosters[1-index]).index(unit.tag)+1),
                    'health':float(unit.health),'health_max':float(unit.health_max),
                    'x':float(unit.pos.x),'y':float(unit.pos.y),'commandable':False})
                continue
            side='friendly' if unit.tag in self.rosters[index] and unit.alliance==raw.Self else (
                 'enemy' if unit.tag in self.enemy_roster and unit.alliance==raw.Enemy else None)
            if side is None:continue
            prefix='f' if side=='friendly' else 'e'
            if unit.tag not in self.aliases[index]:
                self.aliases[index][unit.tag]=prefix+str(1+sum(v.startswith(prefix) for v in self.aliases[index].values()))
            converted=Unit(self.aliases[index][unit.tag],unit.tag,side,float(unit.health),float(unit.health_max),
                           float(unit.pos.x),float(unit.pos.y))
            units.append(converted)
            if side=='friendly':self.last_own_units[index][converted.id]=converted
        own_orders={}
        for unit in response.observation.raw_data.units:
            if unit.tag not in self.rosters[index] or unit.health<=0:continue
            alias=self.aliases[index].get(unit.tag)
            if alias is None:continue
            own_orders[alias]=[{
                'ability_id':int(order.ability_id),
                'target_id':self.aliases[index].get(order.target_unit_tag),
                'x':float(order.target_world_space_pos.x),
                'y':float(order.target_world_space_pos.y),
            } for order in unit.orders]
        frame=response.observation.render_data.map
        if frame.bits_per_pixel!=24 or not frame.data or len(frame.data)!=frame.size.x*frame.size.y*3:
            raise RuntimeError('Missing native RGB framebuffer')
        rgb=np.frombuffer(frame.data,dtype=np.uint8).reshape(frame.size.y,frame.size.x,3).copy()
        if not rgb.any():raise RuntimeError('Native framebuffer is black')
        return Observation(response.observation.game_loop,rgb,tuple(units),self.bounds,metadata={
            'player_id':index+1,'native_player_id':1,'scenario':'cooperative',
            'rgb_source':'SC2 native render; same team camera for both logical agents',
            'camera_mode':self.camera_mode,
            'camera_world':[float(response.observation.raw_data.player.camera.x),
                            float(response.observation.raw_data.player.camera.y)],
            'fog_disabled':False,'visibility':'Shared native team vision; not per-squad sensing',
            'allied_units':allies,'policy_scope':'Own assigned squad only; allied_units cannot be commanded',
            'own_orders':own_orders,
            'task':{'objective':'Work with the allied squad to defeat the opposing Computer/Easy Marine squad',
                    'public_rally_point':list(self.center),
                    'visibility':'Only currently visible enemies; absence is not elimination',
                    'scope':'Both controllers share team victory; native bases are outside this tactical task'}})

    def outcome(self):
        if self.done:return self.done
        if not self.responses or not self.enemy_roster:return None
        units=self.responses[0].observation.raw_data.units
        alive=[sum(u.tag in roster and u.health>0 for u in units) for roster in self.rosters]
        enemy=len(self.enemy_roster-self.dead_enemies)
        counts={'alive':alive,'alive_by_agent':alive,'enemy_remaining_upper_bound':enemy,
                'enemy_confirmed_dead':len(self.enemy_roster&self.dead_enemies)}
        elapsed=self.responses[0].observation.game_loop-self.start_loop
        if elapsed>=self.game_seconds*22.4:
            return {'kind':'game_time_limit','winner':None,**counts,'termination':False,'truncation':True}
        if sum(alive)==0 or enemy==0:
            winner=None if sum(alive)==enemy==0 else 'agents' if enemy==0 else 'bot'
            return {'kind':'cooperative_elimination','winner':winner,**counts,'termination':True,'truncation':False}
        if self.responses[0].player_result:
            return {'kind':'engine_ended','winner':None,**counts,'termination':False,'truncation':True,
                    'valid_cooperative_result':False}
        return None

    def state(self,dispatch_results=None):
        self.views=[self.view(i,self.responses[0]) for i in range(2)]
        self.done=self.outcome()
        players=[]
        for i,view in enumerate(self.views):
            path=self.out/f'p{i+1}_{self.counter:04d}.png'
            Image.fromarray(view.rgb).save(path)
            state=view.state_dict()
            state.update(frame=path.name,frame_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         native_player_id=1,logical_controller_id=i+1)
            players.append(state)
        row={'type':'state','index':self.counter,'players':players,'terminal':self.done,
             'scenario':'cooperative','wall_since_setup':time.monotonic()-self.started,
             'executed_action_loops':[[a.game_loop for a in self.responses[0].actions]],
             'action_errors':[[{'unit_tag':e.unit_tag,'ability_id':e.ability_id,'result':e.result}
                              for e in self.responses[0].action_errors]]}
        if dispatch_results is not None:row['dispatch_results']=dispatch_results
        self.counter+=1
        self.log(row)
        return row

    def observe_current(self):
        if not self.realtime:raise ValueError('Independent observation requires realtime mode')
        self._refresh('observe')
        return self.state()

    def prepare(self,index,value,view,source_loop,origin,request_id=None):
        # A squad can die while its teammate continues. Never construct an
        # invalid zero-actor HOLD fallback for a late or malformed response.
        if value is not None and not any(u.side=='friendly' for u in view.units):
            if type(source_loop) is not int or not 0<=source_loop<=view.game_loop:
                raise ValueError('source_loop must be the nonfuture integer loop used for inference')
            return [],{'player_id':index+1,'request_id':request_id,'requested':value,
                'applied':None,'validation_error':'Controlled squad has no living units',
                'source_loop':source_loop,'origin':origin,'pruned_actor_ids':[],
                'validation_loop':view.game_loop,
                'observation_age_at_validation_loops':view.game_loop-source_loop,
                'owned_command_tags':[],'pre_dispatch_status':'discarded_no_live_assigned_units'}
        return super().prepare(index,value,view,source_loop,origin,request_id)

    def dispatch_one(self,payload):
        if not self.realtime:raise ValueError('Independent dispatch requires realtime mode')
        player=payload.get('player_id')
        source=payload.get('source_loop')
        request=payload.get('request_id')
        if type(player) is not int or player not in (1,2):raise ValueError('player_id must be 1 or 2')
        if type(source) is not int or source<0:raise ValueError('Original integer source_loop required')
        if not isinstance(request,str) or not request or request in self.seen_requests:raise ValueError('Unique request_id required')
        if payload.get('phase')!='policy':raise ValueError('Independent dispatch is a policy operation')
        self.seen_requests.add(request)
        index=player-1
        self.policy_decisions_received[index]+=1
        self._refresh('before_independent_dispatch')
        value,origin=payload['decision'],payload.get('origin','unknown')
        if self.outcome():
            detail=self.terminal_discard(index,value,source,origin,request)
            self.log({'type':'discarded_after_terminal','players':[detail]})
            return self.state([detail])
        actions,detail=self.prepare(index,value,self.view(index,self.responses[0]),source,origin,request)
        self.actions_submitted[index]+=len(actions)
        detail['dispatch_wall_monotonic']=time.monotonic()
        reply=self.controller(index).actions(sc.RequestAction(actions=actions)) if actions else sc.ResponseAction()
        self.record_acceptance(index,detail,reply,'policy')
        self.log({'type':'dispatch','phase':'policy','scheduling':'independent','players':[detail]})
        self._refresh('after_independent_dispatch')
        return self.state([detail])

    def step(self,payload):
        values=payload.get('decisions',[])
        sources=payload.get('source_loops',[v.game_loop for v in self.views])
        origins=payload.get('origins',['unknown']*2)
        requests=payload.get('request_ids',[None]*2)
        if any(len(v)!=2 for v in (values,sources,origins,requests)):
            raise ValueError('Shared dispatch requires two decisions/source loops/origins/request IDs')
        phase=payload.get('phase','unspecified')
        if phase=='policy':self.policy_decisions_received=[v+1 for v in self.policy_decisions_received]
        if self.realtime:self._refresh('before_barrier_dispatch')
        if self.outcome():
            details=[self.terminal_discard(i,values[i],sources[i],origins[i],requests[i]) for i in range(2)]
            return self.state(details)
        details=[]
        for i,value in enumerate(values):
            actions,detail=self.prepare(i,value,self.view(i,self.responses[0]),sources[i],origins[i],requests[i])
            self.actions_submitted[i]+=len(actions)
            detail['dispatch_wall_monotonic']=time.monotonic()
            reply=self.controller(i).actions(sc.RequestAction(actions=actions)) if actions else sc.ResponseAction()
            self.record_acceptance(i,detail,reply,phase)
            details.append(detail)
        self.log({'type':'dispatch','phase':phase,'scheduling':'barrier','players':details})
        self.responses=[t.observation for t in self.env.step([[]])]
        self.capture_events('after_barrier_step')
        self._refresh('after_barrier_dispatch')
        return self.state(details)

    def close(self):
        result=super().close()
        result['cooperative_outcome']=result.pop('duel_outcome')
        result['scenario']='cooperative_2_plus_1_vs_3'
        result['logical_controller_native_players']=[1,1]
        result['native_opponent']={'type':'Computer','difficulty':'Easy','build':'Rush'}
        result['enemy_action_commands_sent']=0
        (self.out/'environment_summary.json').write_text(json.dumps(result,indent=2)+'\n')
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--realtime',action='store_true')
    parser.add_argument('--game-seconds',type=float,default=30)
    parser.add_argument('--step-mul',type=int,default=8)
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--gap',type=float,default=8)
    parser.add_argument('--swap-sides',action='store_true')
    parser.add_argument('--layout',choices=['line','stagger'],default='line')
    parser.add_argument('--health',choices=['full','mixed'],default='full')
    parser.add_argument('--startup-trace',action='store_true')
    parser.add_argument('--camera-mode',choices=['fixed','follow-combat'],default='fixed')
    args=parser.parse_args()
    env=Cooperative(args.output,args.realtime,args.game_seconds,args.step_mul,args.seed,
                    args.gap,args.swap_sides,args.layout,args.health,args.startup_trace,
                    camera_mode=args.camera_mode)
    try:
        emit(env.open())
        for line in sys.stdin:
            payload=json.loads(line)
            if payload['op']=='close':break
            if payload['op']=='step':emit(env.step(payload))
            elif payload['op']=='dispatch_one':emit(env.dispatch_one(payload))
            elif payload['op']=='observe':emit(env.observe_current())
            else:raise ValueError('Unknown operation')
    except Exception as exc:
        emit({'type':'error','error':f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        emit({'type':'closed',**env.close()})


if __name__=='__main__':main()
