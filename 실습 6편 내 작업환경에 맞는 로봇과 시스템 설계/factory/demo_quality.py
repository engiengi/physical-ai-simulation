"""Optional admission rules for newly collected demonstrations."""
import math


def upright_admitted(result, minimum=None):
    if minimum is None:return True
    value=result.get('final_upright_cosine')
    return value is not None and math.isfinite(float(value)) and float(value)>=minimum


def image_time_admitted(anchor, maximum=None):
    if maximum is None:return True
    sampled=anchor.get('simulation_time_s');captured=anchor.get('image_capture_time_s')
    if sampled is None or captured is None:return False
    age=float(sampled)-float(captured)
    return math.isfinite(age) and -.001<=age<=maximum


def release_intervention_admitted(delta, upright, contacts):
    """Offline collection only: intervene while holding an upright box over the receiver."""
    if len(delta)!=3 or not all(math.isfinite(float(x)) for x in [*delta,upright]):return False
    hands=contacts.get('active_robot_colliders',[])
    held=all(any('/'+side+'_hand_' in name for name in hands) for side in ['left','right'])
    return bool(held and not contacts.get('active_environment_colliders') and upright>=.9
                and -.20<delta[0]<.16 and abs(delta[1])<.20 and .12<delta[2]<.60)


def carry_intervention_admitted(upright, speed, contacts):
    """Offline teacher may take over a verified lifted grasp before transport.

    This is a data-collection oracle, not an autonomous policy input.
    Receiver proximity is intentionally not required for transport corrections.
    """
    if not all(math.isfinite(float(x)) for x in (upright, speed)):
        return False
    hands = contacts.get('active_robot_colliders', [])
    held = all(any('/' + side + '_hand_' in name for name in hands)
               for side in ('left', 'right'))
    return bool(held and not contacts.get('active_environment_colliders')
                and upright >= .95 and 0 <= speed < .35)


def carry_release_ready(delta, upright, contacts):
    """Transfer to the already verified support-lowering workspace, not a point.

    This schedules an offline teacher phase only. Actual floor contact, release
    and settling remain necessary; it is never a success predicate.
    """
    return upright >= .94 and release_intervention_admitted(delta,upright,contacts)


def carry_transport_workspace(position, source, initial_robot, yaw, receiver,
                              minimum_extraction=.25):
    """Offline handover only: extracted box and feasible forward-only transport.

    Contact loss with the shelf alone does not prove the carton has cleared it.
    Measure extraction along the source-to-robot direction, and keep extraction
    and the initial turn with the policy. No success predicate is changed.
    """
    values=[*position,*source,*initial_robot,yaw,*receiver,minimum_extraction]
    if not all(math.isfinite(float(x)) for x in values) or minimum_extraction<=0:
        raise ValueError('Finite carry workspace geometry required')
    direction=[initial_robot[i]-source[i] for i in range(2)]
    length=math.hypot(*direction)
    if length<.1:raise ValueError('Source and initial robot position must be distinct')
    extracted=sum((position[i]-source[i])*direction[i]/length for i in range(2))
    delta=[receiver[i]-position[i] for i in range(2)]
    distance=math.hypot(*delta)
    forward=delta[0]*math.cos(yaw)+delta[1]*math.sin(yaw)
    heading_cosine=forward/max(distance,1e-9)
    return dict(admitted=bool(extracted>=minimum_extraction and distance>.35 and heading_cosine>=.5),
                extraction_m=float(extracted),minimum_extraction_m=float(minimum_extraction),
                receiver_distance_m=float(distance),heading_cosine=float(heading_cosine))


class ReleaseInterventionWindow:
    """Offline teacher admission; never changes the deployed learned policy."""
    def __init__(self, start, end, stable_steps=10):
        if not 50<=start<end<2500 or stable_steps<1:
            raise ValueError('Invalid bounded release window')
        self.start,self.end,self.stable_steps=start,end,stable_steps
        self.count=0
        self.previous=None

    def update(self, step, admitted):
        consecutive=self.previous is not None and step==self.previous+1
        self.previous=step
        if not self.start<=step<=self.end or not admitted:
            self.count=0
            return False
        self.count=self.count+1 if consecutive else 1
        return self.count>=self.stable_steps
