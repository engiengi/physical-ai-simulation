"""Passive physical contact evidence for GR00T grasp/release, no robot actions.

Uses the installed NVIDIA PhysxContactReportAPI example's FOUND/PERSISTS/LOST
contract. Active pairs persist through sleeping contacts until CONTACT_LOST.
"""
from pxr import PhysxSchema, PhysicsSchemaTools
import omni.physx
from omni.physx.bindings._physx import ContactEventType


class SupplyContacts:
    def __init__(self, stage, product_paths, emit):
        self.paths=product_paths;self.emit=emit
        self.states={p:{'active':{},'robot_contact_seen':False,'reports':0} for p in product_paths}
        for path in product_paths:
            PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr(0.)
        self.subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.report)

    def reset_trial(self,path):
        self.states[path]={'active':{},'robot_contact_seen':False,'reports':0}

    def report(self,headers,data):
        for header in headers:
            a=str(PhysicsSchemaTools.intToSdfPath(header.collider0))
            b=str(PhysicsSchemaTools.intToSdfPath(header.collider1))
            for path,state in self.states.items():
                other=b if a.startswith(path+'/') or a==path else a if b.startswith(path+'/') or b==path else None
                if other is None:continue
                key=tuple(sorted((a,b)));robot=other.startswith('/World/FactoryG1/')
                state['reports']+=1
                lost=header.type==ContactEventType.CONTACT_LOST
                if lost:state['active'].pop(key,None)
                else:
                    state['active'][key]={'other':other,'robot':robot}
                    state['robot_contact_seen']|=robot
                if header.type in (ContactEventType.CONTACT_FOUND,ContactEventType.CONTACT_LOST):
                    self.emit('supply_contact_transition',object_path=path,colliders=[a,b],robot_contact=robot,
                              transition='lost' if lost else 'found',points=header.num_contact_data)

    def measure(self,path):
        state=self.states[path]
        robot=[v['other'] for v in state['active'].values() if v['robot']]
        support=[v['other'] for v in state['active'].values() if not v['robot']]
        return {'sensor':'PhysX contact FOUND/PERSISTS/LOST, threshold 0',
                'reports':state['reports'],'robot_contact_seen':state['robot_contact_seen'],
                'active_robot_colliders':sorted(set(robot)), 'active_environment_colliders':sorted(set(support)),
                'released_after_observed_contact':bool(state['robot_contact_seen'] and not robot and support)}


class GeometryCheckedSupplyContacts(SupplyContacts):
    """Opt-in offline collection sensor; default course sensor is unchanged."""
    def __init__(self, stage, product_paths, emit):
        super().__init__(stage, product_paths, emit)
        from factory.contact_geometry import StaticContactVerifier
        self.verifiers = {path: StaticContactVerifier(stage, path, emit) for path in product_paths}

    def bind(self, body):
        self.verifiers[str(body.prim_path)].bind(body)

    def measure(self, path):
        raw = super().measure(path)
        rejected = self.verifiers[path].check(raw['active_environment_colliders'])
        keys = {r['other'] for r in rejected}
        support = [name for name in raw['active_environment_colliders'] if name not in keys]
        return dict(raw, sensor=raw['sensor']+'; static pairs checked against live physical bounds',
                    raw_environment_colliders=raw['active_environment_colliders'],
                    rejected_environment_pairs=rejected, active_environment_colliders=support,
                    released_after_observed_contact=bool(raw['robot_contact_seen']
                        and not raw['active_robot_colliders'] and support))
