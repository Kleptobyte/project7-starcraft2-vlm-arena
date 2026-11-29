"""Two native SC2 players using stock PySC2; executed inside the Linux container.

No model or credentials here. The parent supplies separate decisions over stdin.
stdout records prefixed ARENA_JSON are the interface; other output is diagnostic.
The official Flat64 map is unchanged. Debug setup creates a bounded Marine duel;
native bases remain, so the duel outcome is distinct from an engine match result.
"""
import argparse
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
import math
import random
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from absl import flags
from google.protobuf.json_format import MessageToDict
from pysc2.env import sc2_env
from s2clientprotocol import common_pb2 as common
from s2clientprotocol import debug_pb2 as debug
from s2clientprotocol import error_pb2 as error_pb
from s2clientprotocol import raw_pb2 as raw
from s2clientprotocol import sc2api_pb2 as sc
from s2clientprotocol import query_pb2 as query

try:
    from .contracts import Decision, Observation, Unit, validate_decision, hold_decision, unit_action, ATTACK, MOVE, HOLD_POSITION
except ImportError:
    from contracts import Decision, Observation, Unit, validate_decision, hold_decision, unit_action, ATTACK, MOVE, HOLD_POSITION


def emit(value):
    print('ARENA_JSON '+json.dumps(value), flush=True)


class Duel:
    def __init__(self, output, realtime=False, game_seconds=30, step_mul=8, seed=17,
                 gap=8.0, swap_sides=False, layout='line', health='full', startup_trace=False):
        self.out = Path(output)
        self.out.mkdir(parents=True, exist_ok=True)
        self.realtime = realtime
        self.game_seconds = game_seconds
        self.step_mul = step_mul
        self.seed = seed
        self.startup_trace = startup_trace
        if not 6 <= gap <= 24:raise ValueError('gap must be between 6 and 24 world units')
        self.gap = gap
        self.swap_sides = swap_sides
        if layout not in ('line','stagger') or health not in ('full','mixed'):
            raise ValueError('Unsupported layout/health scenario')
        self.layout,self.health = layout,health
        self.env = None
        self.rosters = [set(), set()]
        self.aliases = [{}, {}]
        self.dead_own = [set(), set()]
        self.last_own_units = [{}, {}]
        self.responses = []
        self.views = []
        self.counter = 0
        self.start_loop = 0
        self.started = None
        self.done = None
        self.actions_submitted = [0, 0]
        self.accepted_policy_commands = [0, 0]
        self.accepted_vlm_commands = [0, 0]
        self.policy_decisions_received = [0, 0]
        self.accepted_policy_decisions = [0, 0]
        self.accepted_vlm_decisions = [0, 0]
        self.accepted_exact_vlm_decisions = [0, 0]
        self.accepted_pruned_vlm_decisions = [0, 0]
        self.discarded_policy_decisions = [0, 0]
        self.discarded_after_terminal = [0, 0]
        self.continued_policy_decisions = [0, 0]
        self.seen_requests = set()
        self.events = []

    def log(self, row):
        row = {'wall_monotonic': time.monotonic(), **row}
        self.events.append(row)
        with (self.out/'environment.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')

    def open_native(self, **kwargs):
        """Record initialization stages; optional protocol output ends before setup."""
        def stage(name, **details):
            with (self.out/'startup.jsonl').open('a') as f:
                f.write(json.dumps({'stage':name,'wall_monotonic':time.monotonic(),
                                    **details})+'\n')

        previous = flags.FLAGS.sc2_verbose_protocol
        if self.startup_trace:flags.FLAGS.sc2_verbose_protocol = 20
        phase = 'create_join'
        try:
            stage(phase)
            self.env = sc2_env.SC2Env(**kwargs)
            phase = 'reset'
            stage(phase)
            self.responses = [t.observation for t in self.env.reset()]
            stage('ready',game_loops=[r.observation.game_loop for r in self.responses])
        except Exception as exc:
            stage('error',phase=phase,error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            flags.FLAGS.sc2_verbose_protocol = previous

    def capture_events(self, label):
        """Preserve transient native events from *every* observation RPC.

        state() may later save another observation. A pre-dispatch Observe must
        not silently consume action failures or execution events in between.
        """
        players = []
        for i,response in enumerate(self.responses):
            self.dead_own[i].update(set(response.observation.raw_data.event.dead_units) & self.rosters[i])
            players.append({'player_id':i+1,'game_loop':response.observation.game_loop,
                'dead_tags':list(response.observation.raw_data.event.dead_units),
                'executed_action_loops':[a.game_loop for a in response.actions],
                'observed_actions':[MessageToDict(a,preserving_proto_field_name=True)
                                    for a in response.actions],
                'action_errors':[{'unit_tag':e.unit_tag,'ability_id':e.ability_id,'result':e.result}
                                 for e in response.action_errors]})
        self.log({'type':'native_events','phase':label,'players':players})

    def open(self):
        if not flags.FLAGS.is_parsed():
            flags.FLAGS(['sc2-arena'], known_only=True)
        interface = sc.InterfaceOptions(raw=True, score=True)
        interface.render.resolution.x, interface.render.resolution.y = 640, 480
        interface.render.minimap_resolution.x = interface.render.minimap_resolution.y = 128
        interface.render.width = 32
        self.open_native(
            map_name='Flat64',
            players=[sc2_env.Agent(sc2_env.Race.terran, 'Agent A'),
                     sc2_env.Agent(sc2_env.Race.terran, 'Agent B')],
            agent_interface_format=[interface, interface], version='4.10.0',
            realtime=self.realtime, visualize=False, disable_fog=False,
            step_mul=self.step_mul, score_index=-1, random_seed=self.seed,
            game_steps_per_episode=int((self.game_seconds+30)*22.4))
        self.capture_events('reset')
        ids = [o.observation.player_common.player_id for o in self.responses]
        if ids != [1, 2]:
            raise RuntimeError(f'Unexpected native player IDs: {ids}')
        area = self.env._game_info[0].start_raw.playable_area
        self.bounds = (area.p0.x, area.p0.y, area.p1.x, area.p1.y)
        center = ((area.p0.x+area.p1.x)/2, (area.p0.y+area.p1.y)/2)
        self.center = center
        setup = []
        # Keep native buildings so melee victory rules do not terminate setup.
        workers = [u.tag for o in self.responses for u in o.observation.raw_data.units
                   if u.alliance == raw.Self and u.unit_type == 45]
        if workers:
            setup.append(debug.DebugCommand(kill_unit=debug.DebugKillUnit(tag=workers)))
        for owner, dx in ((1, -self.gap/2), (2, self.gap/2)):
            if self.swap_sides:dx=-dx
            for unit_index,dy in enumerate((-1.5, 0, 1.5)):
                stagger = (unit_index-1)*(1 if dx<0 else -1) if self.layout=='stagger' else 0
                setup.append(debug.DebugCommand(create_unit=debug.DebugCreateUnit(
                    unit_type=48, owner=owner,
                    pos=common.Point2D(x=center[0]+dx+stagger, y=center[1]+dy), quantity=1)))
        self.env._controllers[0].debug(setup)
        camera = sc.Action(action_raw=raw.ActionRaw(camera_move=raw.ActionRawCameraMove(
            center_world_space=common.Point(x=center[0], y=center[1]))))
        for attempt in range(8):
            self.responses = [t.observation for t in self.env.step([[camera], [camera]], step_mul=1)]
            self.capture_events('setup')
            self.rosters = [{u.tag for u in o.observation.raw_data.units
                             if u.unit_type == 48 and u.alliance == raw.Self and u.health > 0}
                            for o in self.responses]
            if [len(r) for r in self.rosters] == [3, 3]:
                break
        if [len(r) for r in self.rosters] != [3, 3]:
            raise RuntimeError('Setup did not create two three-Marine rosters')
        initial_health = []
        for i,roster in enumerate(self.rosters):
            values = [45,30,15] if self.health=='mixed' else [45,45,45]
            random.Random(self.seed+i).shuffle(values)
            initial_health.append(dict(zip(sorted(roster),values)))
        if self.health=='mixed':
            self.env._controllers[0].debug([debug.DebugCommand(unit_value=debug.DebugSetUnitValue(
                unit_value=debug.DebugSetUnitValue.Life,unit_tag=tag,value=value))
                for roster in initial_health for tag,value in roster.items()])
            for attempt in range(8):
                self.responses = [t.observation for t in self.env.step([[],[]],step_mul=1)]
                self.capture_events('initial_health')
                actual_health=[{u.tag:u.health for u in response.observation.raw_data.units
                                if u.tag in self.rosters[i]} for i,response in enumerate(self.responses)]
                self.log({'type':'setup_health_check','attempt':attempt,
                          'actual':actual_health,'expected':initial_health})
                if actual_health==initial_health:break
        for i,response in enumerate(self.responses):
            actual={u.tag:u.health for u in response.observation.raw_data.units if u.tag in self.rosters[i]}
            if actual!=initial_health[i]:
                raise RuntimeError(f'Initial Marine health differs from declared scenario: player {i+1}, actual {actual}, expected {initial_health[i]}')
        self.start_loop = min(o.observation.game_loop for o in self.responses)
        self.started = time.monotonic()
        self.log({'type':'setup', 'native_player_ids':ids, 'rosters':[sorted(r) for r in self.rosters],
                  'realtime':self.realtime, 'fog_disabled':False, 'map':'Flat64',
                  'seed':self.seed, 'start_loop':self.start_loop,
                  'gap':self.gap,'swap_sides':self.swap_sides,
                  'layout':self.layout,'health_profile':self.health,
                  'initial_owned_units':[[{'tag':u.tag,'health':u.health,'x':u.pos.x,'y':u.pos.y}
                     for u in o.observation.raw_data.units if u.tag in self.rosters[i]]
                     for i,o in enumerate(self.responses)],
                  'runtime':{'python':sys.version,'pysc2':version('pysc2'),
                             'protobuf':version('protobuf'),'numpy':version('numpy')},
                  'render':'native RGB 640x480 per player',
                  'scenario':'Three Marines per player; native bases excluded from duel policy and result',
                  'pysc2_private_api':'Pinned 4.0.0: _controllers, _parallel and _game_info used for setup, fresh observations, validated dispatch and replay'})
        return self.state()

    def view(self, index, response):
        observation = response.observation
        self.dead_own[index].update(set(observation.raw_data.event.dead_units) & self.rosters[index])
        self.dead_own[index].update(u.tag for u in observation.raw_data.units
                                   if u.tag in self.rosters[index] and u.health<=0)
        units = []
        for unit in sorted(observation.raw_data.units, key=lambda u:u.tag):
            if (unit.tag not in self.rosters[0] | self.rosters[1]
                or unit.alliance not in (raw.Self, raw.Enemy)
                or unit.display_type != raw.Visible or unit.health <= 0):
                continue
            side = 'friendly' if unit.alliance == raw.Self else 'enemy'
            prefix = 'f' if side == 'friendly' else 'e'
            if unit.tag not in self.aliases[index]:
                count = sum(v.startswith(prefix) for v in self.aliases[index].values())
                self.aliases[index][unit.tag] = prefix+str(count+1)
            converted = Unit(self.aliases[index][unit.tag], unit.tag, side,
                             float(unit.health), float(unit.health_max), float(unit.pos.x), float(unit.pos.y))
            units.append(converted)
            if side=='friendly':self.last_own_units[index][converted.id]=converted
        frame = observation.render_data.map
        if frame.bits_per_pixel != 24 or len(frame.data) != frame.size.x*frame.size.y*3 or not frame.data:
            raise RuntimeError('Missing native RGB framebuffer')
        rgb = np.frombuffer(frame.data, dtype=np.uint8).reshape(frame.size.y, frame.size.x, 3).copy()
        if not rgb.any():
            raise RuntimeError('Native framebuffer is black')
        return Observation(observation.game_loop, rgb, tuple(units), self.bounds,
                           metadata={'player_id':index+1, 'coordinates':'World x right; y up',
                                     'rgb_source':'SC2 native render', 'fog_disabled':False,
                                     'policy_scope':'Spawned Marines only; visible enemies only',
                                     'task':{'objective':'Find and defeat the opposing Marine squad',
                                             'public_rally_point':list(self.center),
                                             'visibility':'Only currently visible enemies are reported; absence is not elimination',
                                             'scope':'Native bases are outside this tactical task'}})

    def outcome(self):
        # Adjudicator may combine OWN observations; each policy receives only its own view.
        alive = [sum(u.alliance==raw.Self and u.tag in self.rosters[i] and u.health>0
                     for u in o.observation.raw_data.units) for i,o in enumerate(self.responses)]
        if self.done:return self.done
        elapsed = max(o.observation.game_loop for o in self.responses)-self.start_loop
        # If the first observation of elimination is at/after the deadline, its
        # exact time is unknown. Censor instead of attributing a late victory.
        if elapsed >= self.game_seconds*22.4:
            return {'kind':'game_time_limit','winner':None,'alive':alive,
                    'termination':False,'truncation':True}
        if alive == [0, 0]:
            return {'kind':'duel_elimination', 'winner':None, 'alive':alive,'termination':True,'truncation':False}
        if 0 in alive:
            return {'kind':'duel_elimination', 'winner':2 if alive[0]==0 else 1, 'alive':alive,'termination':True,'truncation':False}
        if any(o.player_result for o in self.responses):
            return {'kind':'engine_ended', 'winner':None, 'alive':alive,
                    'termination':False,'truncation':True,'valid_duel_result':False}
        return None

    def state(self, dispatch_results=None):
        self.views = [self.view(i,o) for i,o in enumerate(self.responses)]
        self.done = self.outcome()
        loops = [v.game_loop for v in self.views]
        if not self.realtime and len(set(loops)) != 1:
            raise RuntimeError('Stepped players have unequal simulation loops')
        players = []
        for i,view in enumerate(self.views):
            path = self.out/f'p{i+1}_{self.counter:04d}.png'
            Image.fromarray(view.rgb).save(path)
            state = view.state_dict()
            state['frame'] = path.name
            state['frame_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            state['native_player_id'] = i+1
            players.append(state)
        row = {'type':'state', 'index':self.counter, 'players':players,
               'terminal':self.done, 'wall_since_setup':time.monotonic()-self.started,
               'executed_action_loops':[[a.game_loop for a in o.actions] for o in self.responses],
               'action_errors':[[{'unit_tag':e.unit_tag,'ability_id':e.ability_id,'result':e.result}
                                  for e in o.action_errors] for o in self.responses]}
        if dispatch_results is not None:
            row['dispatch_results'] = dispatch_results
        self.counter += 1
        self.log(row)
        return row

    def controller(self, index):
        return self.env._controllers[index]

    def retreat_direction(self, index):
        return (-1 if index == 0 else 1) * (-1 if self.swap_sides else 1)

    def compile(self, index, decision, view):
        commands = validate_decision(decision, view)
        current = {u.id:u for u in view.units}
        actions = []
        controller = self.controller(index)
        for command in commands:
            actors = [current[uid] for uid in command.unit_ids]
            if any(u.tag not in self.rosters[index] for u in actors):
                raise ValueError('Command tried to control another native player')
            tags = [u.tag for u in actors]
            if command.action == 'ATTACK':
                actions.append(unit_action(ATTACK,tags,target=current[command.target_id].tag))
            elif command.action in ('MOVE','RETREAT'):
                if command.action == 'RETREAT':
                    enemies = [u for u in view.units if u.side=='enemy']
                    cx = sum(u.x for u in actors)/len(actors)
                    cy = sum(u.y for u in actors)/len(actors)
                    ex = sum(u.x for u in enemies)/len(enemies) if enemies else self.center[0]
                    ey = sum(u.y for u in enemies)/len(enemies) if enemies else self.center[1]
                    dx,dy = cx-ex,cy-ey
                    norm = math.hypot(dx,dy)
                    if norm < .01:
                        dx,dy,norm = self.retreat_direction(index),0,1
                    x0,y0,x1,y1 = view.bounds
                    x = min(x1-.5,max(x0+.5,cx+4*dx/norm))
                    y = min(y1-.5,max(y0+.5,cy+4*dy/norm))
                else:
                    x,y = command.x,command.y
                for unit in actors:
                    if math.hypot(unit.x-x,unit.y-y)>.05:
                        answer = controller.query(query.RequestQuery(pathing=[query.RequestQueryPathing(
                            unit_tag=unit.tag,end_pos=common.Point2D(x=x,y=y))]))
                        if not answer.pathing or answer.pathing[0].distance<=0:
                            raise ValueError('Destination is not pathable')
                actions.append(unit_action(MOVE,tags,point=(x,y)))
            else:
                actions.append(unit_action(HOLD_POSITION,tags))
        return actions

    def prepare(self, index, value, view, source_loop, origin, request_id=None):
        if type(source_loop) is not int or not 0 <= source_loop <= view.game_loop:
            raise ValueError('source_loop must be the nonfuture integer loop used for inference')
        if value is None:
            return [], {'player_id':index+1,'request_id':request_id,'requested':None,
                'applied':None,'validation_error':None,'source_loop':source_loop,'origin':origin,
                'pruned_actor_ids':[],'validation_loop':view.game_loop,
                'observation_age_at_validation_loops':view.game_loop-source_loop,
                'owned_command_tags':[],'pre_dispatch_status':'continued_without_command'}
        error = None
        pruned = []
        no_live_requested = False
        try:
            decision = Decision.model_validate(value)
            if self.realtime:
                # Only confirmed deaths of previously assigned OWN units can
                # alter intent. Unknown IDs and enemy actors remain errors.
                known_dead_ids = {alias for tag,alias in self.aliases[index].items()
                                  if tag in self.rosters[index] and tag in self.dead_own[index]}
                # Validate the complete original intent before pruning. Retain
                # known past own units for ID validation only; enemy targets
                # still come exclusively from the fresh visible observation.
                current_ids = {u.id for u in view.units}
                historical_actors = tuple(u for uid,u in self.last_own_units[index].items()
                                          if uid in known_dead_ids and uid not in current_ids)
                validate_decision(decision,replace(view,units=view.units+historical_actors))
                commands = []
                for command in decision.actions:
                    actors = [uid for uid in command.unit_ids if uid not in known_dead_ids]
                    pruned.extend(uid for uid in command.unit_ids if uid in known_dead_ids)
                    if actors:commands.append(command.model_copy(update={'unit_ids':actors}))
                if commands:
                    decision = Decision(actions=commands,reason=decision.reason)
                else:
                    no_live_requested = True
            action = [] if no_live_requested else self.compile(index,decision,view)
        except (ValueError,TypeError) as exc:
            error = str(exc)
            decision = hold_decision(view, 'Rejected decision; hold living owned units')
            action = self.compile(index,decision,view)
            origin = 'validation_fallback'
        detail = {'player_id':index+1, 'request_id':request_id,
                  'requested':value, 'applied':None if no_live_requested else decision.model_dump(),
                  'validation_error':error, 'source_loop':source_loop, 'origin':origin,
                  'pruned_actor_ids':list(dict.fromkeys(pruned)),
                  'validation_loop':view.game_loop,
                  'observation_age_at_validation_loops':view.game_loop-source_loop,
                  'owned_command_tags':[list(a.action_raw.unit_command.unit_tags) for a in action]}
        if no_live_requested:detail['pre_dispatch_status']='discarded_no_live_requested_actors'
        return action, detail

    def record_acceptance(self, index, detail, reply, phase):
        results = list(reply.result)
        count = len(detail['owned_command_tags'])
        accepted = sum(result==error_pb.Success for result in results)
        fully_accepted = len(results)==count and accepted==count and count>0
        detail.update({'engine_action_results':results, 'accepted_commands':accepted,
                       'submitted_commands':count, 'native_fully_accepted':fully_accepted})
        fallback = detail['origin'] in ('validation_fallback','format_fallback')
        pruned = bool(detail.get('pruned_actor_ids'))
        detail['decision_exactly_accepted'] = fully_accepted and not fallback and not pruned
        detail['status'] = (detail['pre_dispatch_status'] if detail.get('pre_dispatch_status') else
                            'fallback_submitted' if fallback else
                            'accepted_pruned' if fully_accepted and pruned else
                            'accepted' if fully_accepted else
                            'partially_accepted' if accepted else 'engine_rejected')
        if phase=='policy':
            if detail.get('pre_dispatch_status')=='continued_without_command':
                self.continued_policy_decisions[index] += 1
                return
            self.accepted_policy_commands[index] += accepted
            if detail['origin']=='ollama':self.accepted_vlm_commands[index] += accepted
            if fully_accepted and not fallback:
                self.accepted_policy_decisions[index] += 1
                if detail['origin']=='ollama':
                    self.accepted_vlm_decisions[index] += 1
                    if pruned:self.accepted_pruned_vlm_decisions[index] += 1
                    else:self.accepted_exact_vlm_decisions[index] += 1
            else:
                self.discarded_policy_decisions[index] += 1

    def terminal_discard(self, index, value, source_loop, origin, request_id=None):
        self.discarded_policy_decisions[index] += 1
        self.discarded_after_terminal[index] += 1
        return {'player_id':index+1,'request_id':request_id,'requested':value,
                'source_loop':source_loop,'origin':origin,
                'status':'discarded_after_terminal','accepted_commands':0,'submitted_commands':0}

    def observe_current(self):
        if not self.realtime:
            raise ValueError('Independent observation is supported only in realtime mode')
        self.responses = self.env._parallel.run(c.observe for c in self.env._controllers)
        self.capture_events('observe')
        return self.state()

    def dispatch_one(self, payload):
        """Dispatch one completed inference; never step or command its opponent.

        The worker serializes controller RPCs. Both current observations are read
        for adjudication, but only the selected native player receives an action.
        source_loop belongs to the request, which may predate several responses
        returned while the other player's inferences completed.
        """
        if not self.realtime:
            raise ValueError('Independent dispatch requires realtime=True')
        player_id = payload.get('player_id')
        if type(player_id) is not int or player_id not in (1,2):
            raise ValueError('player_id must be 1 or 2')
        source_loop = payload.get('source_loop')
        if type(source_loop) is not int or source_loop < 0:
            raise ValueError('Independent dispatch requires its original integer source_loop')
        request_id = payload.get('request_id')
        if not isinstance(request_id,str) or not request_id or request_id in self.seen_requests:
            raise ValueError('Independent dispatch requires a unique request_id')
        if payload.get('phase')!='policy':
            raise ValueError('Independent dispatch is a policy operation')
        self.seen_requests.add(request_id)
        index = player_id-1
        value, origin = payload['decision'], payload.get('origin','unknown')
        self.policy_decisions_received[index] += 1
        self.responses = self.env._parallel.run(c.observe for c in self.env._controllers)
        self.capture_events('before_independent_dispatch')
        # Every Observe consumes that client's transient death events. Update
        # both histories before a second Observe can replace either response.
        fresh_views = [self.view(i,response) for i,response in enumerate(self.responses)]
        if self.outcome():
            detail = self.terminal_discard(index,value,source_loop,origin,request_id)
            self.log({'type':'discarded_after_terminal','scheduling':'independent','players':[detail]})
            return self.state([detail])
        fresh = fresh_views[index]
        actions, detail = self.prepare(index,value,fresh,source_loop,origin,request_id)
        self.actions_submitted[index] += len(actions)
        detail['dispatch_wall_monotonic'] = time.monotonic()
        reply = (self.env._controllers[index].actions(sc.RequestAction(actions=actions))
                 if actions else sc.ResponseAction())
        self.record_acceptance(index,detail,reply,'policy')
        self.log({'type':'dispatch','phase':'policy','scheduling':'independent','players':[detail]})
        # Do not use SC2Env.step here: independent realtime dispatch must not
        # submit even an empty action request to the other participant.
        self.responses = self.env._parallel.run(c.observe for c in self.env._controllers)
        self.capture_events('after_independent_dispatch')
        return self.state([detail])

    def step(self, payload):
        source_loops = payload.get('source_loops',[v.game_loop for v in self.views])
        if len(payload['decisions'])!=2 or len(source_loops)!=2:
            raise ValueError('Shared dispatch requires two decisions and source loops')
        origins = payload.get('origins',['unknown','unknown'])
        request_ids = payload.get('request_ids',[None,None])
        if len(origins)!=2 or len(request_ids)!=2:raise ValueError('Shared dispatch requires two origins/request IDs')
        phase = payload.get('phase','unspecified')
        if phase=='policy':
            self.policy_decisions_received = [v+1 for v in self.policy_decisions_received]
        if self.realtime:
            self.responses = self.env._parallel.run(c.observe for c in self.env._controllers)
            self.capture_events('before_barrier_dispatch')
        if self.outcome():
            details = [self.terminal_discard(i,value,source_loops[i],origins[i],request_ids[i])
                       for i,value in enumerate(payload['decisions'])] if phase=='policy' else []
            self.log({'type':'discarded_after_terminal','source_loops':source_loops,
                      'decisions':payload['decisions'],'players':details})
            return self.state(details)
        fresh = [self.view(i,o) for i,o in enumerate(self.responses)]
        actions = []
        details = []
        for i, value in enumerate(payload['decisions']):
            action, detail = self.prepare(i,value,fresh[i],source_loops[i],origins[i],request_ids[i])
            actions.append(action)
            self.actions_submitted[i] += len(action)
            detail['dispatch_wall_monotonic'] = time.monotonic()
            details.append(detail)
        # Capture native acceptance instead of equating submission with execution.
        replies = self.env._parallel.run((c.actions,sc.RequestAction(actions=commands))
                                          for c,commands in zip(self.env._controllers,actions))
        for i,reply in enumerate(replies):
            self.record_acceptance(i,details[i],reply,phase)
        self.log({'type':'dispatch', 'phase':phase, 'scheduling':'barrier','players':details})
        # SC2Env still owns joint stepping/observation; commands were sent above.
        self.responses = [t.observation for t in self.env.step([[],[]])]
        self.capture_events('after_barrier_step')
        return self.state(details)

    def close(self):
        replay = None
        replay_error = None
        if self.env:
            try:
                path = self.out/'match.SC2Replay'
                path.write_bytes(self.env._controllers[0].save_replay())
                replay = {'file':path.name,'bytes':path.stat().st_size,
                          'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            except Exception as exc:
                replay_error = f'{type(exc).__name__}: {exc}'
            finally:
                self.env.close()
        result = {'duel_outcome':self.done, 'engine_match_result':'Not adjudicated: native bases are preserved',
                  'realtime':self.realtime,'observations_per_player':self.counter,
                  'actions_submitted_including_setup':self.actions_submitted,
                  'accepted_policy_commands':self.accepted_policy_commands,
                  'accepted_vlm_commands':self.accepted_vlm_commands,
                  'policy_decisions_received':self.policy_decisions_received,
                  'accepted_policy_decisions':self.accepted_policy_decisions,
                  'accepted_vlm_decisions':self.accepted_vlm_decisions,
                  'accepted_exact_vlm_decisions':self.accepted_exact_vlm_decisions,
                  'accepted_pruned_vlm_decisions':self.accepted_pruned_vlm_decisions,
                  'discarded_policy_decisions':self.discarded_policy_decisions,
                  'discarded_after_terminal':self.discarded_after_terminal,
                  'continued_policy_decisions':self.continued_policy_decisions,
                  'decision_count_scope':'Received decisions only; accepted includes explicitly recorded removal of confirmed-dead own actors; discarded includes fallbacks and partial native rejection',
                  'replay':replay,'replay_error':replay_error}
        (self.out/'environment_summary.json').write_text(json.dumps(result,indent=2)+'\n')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    args = parser.parse_args()
    duel = Duel(args.output,args.realtime,args.game_seconds,args.step_mul,args.seed,args.gap,args.swap_sides,args.layout,args.health,args.startup_trace)
    try:
        emit(duel.open())
        for line in sys.stdin:
            payload = json.loads(line)
            if payload['op']=='close':break
            if payload['op']=='step':emit(duel.step(payload))
            elif payload['op']=='dispatch_one':emit(duel.dispatch_one(payload))
            elif payload['op']=='observe':emit(duel.observe_current())
            else:raise ValueError('Unknown operation')
    except Exception as exc:
        emit({'type':'error','error':f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        emit({'type':'closed',**duel.close()})


if __name__=='__main__':main()
