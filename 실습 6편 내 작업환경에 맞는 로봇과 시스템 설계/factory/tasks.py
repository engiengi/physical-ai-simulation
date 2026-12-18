"""Event-sourced process gates. Observations must come from the live simulator."""
from dataclasses import dataclass
import math
import time

@dataclass
class ObjectState:
    object_id: str
    position: tuple
    velocity: tuple
    observed_at: float
    quality: str = 'uninspected'
    holder: str = 'unassigned'

class FactoryTasks:
    def __init__(self, emit, inspection_authority='reasoner'):
        if inspection_authority not in {'reasoner','consensus_baseline'}:raise ValueError('Unknown inspection authority')
        self.inspection_authority=inspection_authority
        self.emit = emit
        self.objects = {}
        self.tasks = {}
        self.alerts = []
        self.observations = {}

    def observe(self, obj: ObjectState):
        if not obj.object_id or len(obj.position)!=3 or len(obj.velocity)!=3:
            raise ValueError('Object ID and 3D position/velocity are required')
        if not all(math.isfinite(v) for v in (*obj.position,*obj.velocity,obj.observed_at)):
            raise ValueError('Non-finite object observation')
        previous=self.objects.get(obj.object_id)
        if previous:
            if obj.observed_at<=previous.observed_at:
                raise ValueError('Object observation timestamp did not advance')
            obj.quality=previous.quality if obj.quality=='uninspected' else obj.quality
            obj.holder=previous.holder
        self.objects[obj.object_id] = obj
        self.observations[obj.object_id]=self.observations.get(obj.object_id,0)+1
        self.emit('object_observed', **obj.__dict__)

    def inspect(self, object_id, model_decision, baseline_decision):
        choices={'good','defect','uncertain'}
        if model_decision not in choices or baseline_decision not in choices:
            raise ValueError('Invalid inspection decision')
        decision=model_decision if self.inspection_authority=='reasoner' else (model_decision if model_decision==baseline_decision else 'uncertain')
        self.objects[object_id].quality=decision
        self.emit('inspection_decision',object_id=object_id,model=model_decision,
                  baseline=baseline_decision,decision=decision,authority=self.inspection_authority,
                  baseline_role='evaluation_only' if self.inspection_authority=='reasoner' else 'consensus_veto')
        return decision

    def transition(self, task_id, robot, status, **details):
        allowed = {'pending': {'started'}, 'started': {'running', 'failed'},
                   'running': {'succeeded', 'failed'}, 'failed': {'retrying'},
                   'retrying': {'started'}, 'succeeded': set()}
        prior = self.tasks.get(task_id, 'pending')
        if status not in allowed[prior]:
            raise ValueError(f'Illegal task transition {prior} -> {status}')
        self.tasks[task_id] = status
        self.emit('production_task', task_id=task_id, robot=robot, previous=prior,
                  status=status, **details)

    def confirm_handoff(self, object_id, recipient, center, half_extent, max_speed=.05, required_quality='good'):
        if required_quality not in {'good','uninspected'}:
            raise ValueError('Unsupported handoff quality requirement')
        if required_quality=='uninspected' and recipient!='conveyor_feed':
            raise ValueError('Only the upstream conveyor feed accepts uninspected material')
        obj = self.objects[object_id]
        fresh = 0 <= time.monotonic()-obj.observed_at < 1
        inside = all(abs(p-c) <= h for p,c,h in zip(obj.position,center,half_extent))
        stable = math.sqrt(sum(v*v for v in obj.velocity)) <= max_speed
        duplicate=obj.holder==recipient
        observed_twice=self.observations[object_id]>=2
        accepted = fresh and inside and stable and obj.quality == required_quality and not duplicate and observed_twice
        self.emit('physical_handoff', object_id=object_id, recipient=recipient,
                  fresh=fresh, inside=inside, stable=stable, quality=obj.quality,
                  duplicate=duplicate,observed_twice=observed_twice,required_quality=required_quality,accepted=accepted)
        if accepted: obj.holder = recipient
        return accepted

    def patrol_alert(self, zone, person_id, position, screenshot, localization_source):
        # Production task state is intentionally untouched.
        alert = dict(zone=zone, person_id=person_id, position=position,
                     screenshot=screenshot, localization_source=localization_source)
        self.alerts.append(alert)
        self.emit('restricted_zone_entry', **alert)
