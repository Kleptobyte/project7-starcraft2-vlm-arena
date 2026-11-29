"""Running-clock worker that pursues a target that is no longer visible.

An ATTACK whose target has left view becomes an attack-move to the position
where the squad last saw that target. Every other order is handled by the
unchanged worker.
"""
from google.protobuf.json_format import MessageToDict

try:
    from arena import live_worker
    from arena.contracts import ATTACK, unit_action
except ImportError:  # The container runs the copied source as flat scripts.
    import live_worker
    from contracts import ATTACK, unit_action


class PursueWorker(live_worker.LiveWorker):
    def view(self, index, response):
        seen = self.__dict__.setdefault('last_enemy', [{}, {}])
        result = super().view(index, response)
        for unit in result.units:
            if unit.side == 'enemy':
                seen[index][unit.id] = (unit.x, unit.y)
        return result

    def prepare(self, index, value, view, source_loop, origin, request_id=None):
        intent = (value or {}).get('actions', [])
        visible = {u.id for u in view.units if u.side == 'enemy' and u.health > 0}
        own = {u.id: u for u in view.units if u.side == 'friendly' and u.health > 0 and u.tag in self.rosters[index]}
        seen = self.__dict__.get('last_enemy', [{}, {}])[index]
        if len(intent) == 1 and intent[0]['action'] == 'ATTACK':
            target = intent[0]['target_id']
            actors = [own[i] for i in intent[0]['unit_ids'] if i in own]
            if target not in visible and target in seen and actors and 0 <= source_loop <= view.game_loop:
                x, y = seen[target]
                tags = [u.tag for u in actors]
                actions = [unit_action(ATTACK, tags, point=(x, y))]
                return actions, {
                    'player_id': index + 1, 'request_id': request_id, 'requested': value,
                    'applied': {'actions': [{'action': 'ATTACK_MOVE', 'unit_ids': [u.id for u in actors],
                                             'target_id': target, 'x': x, 'y': y}],
                                'reason': 'Target not visible; attack-move to its last seen position'},
                    'validation_error': None, 'source_loop': source_loop, 'origin': origin, 'pursuit': True,
                    'pruned_actor_ids': [], 'validation_loop': view.game_loop,
                    'observation_age_at_validation_loops': view.game_loop - source_loop,
                    'unavailable_actors': sorted(set(intent[0]['unit_ids']) - set(own)),
                    'unavailable_targets': [target], 'deduplicated_actors': [],
                    'owned_command_tags': [tags],
                    'native_commands': [MessageToDict(a.action_raw.unit_command, preserving_proto_field_name=True)
                                        for a in actions]}
        return super().prepare(index, value, view, source_loop, origin, request_id)


if __name__ == '__main__':
    live_worker.LiveWorker = PursueWorker
    live_worker.main()
