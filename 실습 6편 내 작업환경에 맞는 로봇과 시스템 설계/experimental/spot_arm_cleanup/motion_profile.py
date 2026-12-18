"""Measured phase completion; never change grasp targets or physical scoring."""
import math


def trajectory_duration(profile, phase, nominal, start, target):
    """Time a cubic smoothstep from measured joints, keeping contact dwell."""
    if profile not in ('baseline', 'responsive', 'adaptive'):
        raise ValueError('Unknown motion profile')
    # Preserve contact approach, initial lift and placement. The compliant
    # gripper can finish enclosing an item during the beginning of the lift.
    # A shorter candidate missed a packing protector; retain contact timing
    # while testing reductions of free-space motion and redundant stowing.
    if profile != 'adaptive' or phase in (
            'descend','descend_cargo','grasp','grasp_cargo','lift','lift_cargo',
            'lower_into_tray','lower_bin','release_tray','release_bin','abort_lift'):
        return float(nominal)
    if not len(start) or len(start)!=len(target):raise ValueError('Invalid joint vector')
    distances=[abs(float(a)-float(b)) for a,b in zip(start,target)]
    if not all(math.isfinite(v) for v in distances):raise ValueError('Non-finite joint target')
    delta=max(distances)
    # Cubic smoothstep peak velocity=1.5*d/T, acceleration=6*d/T^2.
    # Stay within the existing 1.5 rad/s actuator limit and 3 rad/s^2.
    floor=.35 if phase.startswith('stow') else 1.0
    return max(floor,delta,math.sqrt(2.*delta))


class PhaseGate:
    def __init__(self, profile):
        if profile not in ('baseline', 'responsive', 'adaptive'):
            raise ValueError('Unknown motion profile')
        self.profile = profile
        self.stable_since = None
        self.completion = None

    def reset(self):
        self.stable_since = None
        self.completion = None

    def ready(self, elapsed, duration, joint_error, joint_speed, tcp_error=0.):
        if self.profile == 'baseline':
            self.completion = 'fixed_wait'
            return elapsed > duration + .8
        values = (elapsed, duration, joint_error, joint_speed, tcp_error)
        if not all(math.isfinite(v) for v in values):
            raise RuntimeError('Non-finite arm feedback')
        # Keep every trajectory and grasp/release dwell intact. Remove only
        # the unconditional 0.8 s pause after a phase has physically settled.
        settled = elapsed >= duration and joint_error < .06 and joint_speed < .15 and tcp_error < .025
        if settled:
            if self.stable_since is None:
                self.stable_since = elapsed
            if elapsed - self.stable_since >= .20:
                self.completion = 'measured_settle'
                return True
        else:
            self.stable_since = None
        # Loaded compliant joints can retain a static pose error. Keep the
        # established timing in that case; do not silently relax the early-
        # completion tolerances or claim that the target pose was reached.
        if elapsed > duration + .8:
            self.completion = 'fixed_wait'
            return True
        return False
