"""Review-only loaded turn-to-walk transition, using current measured poses.

The recorded grasp already turns away from the shelf. Continue that velocity
instead of stopping and starting a second turn. No motion/pose replay is used
after the handoff; the receiver and actual heading determine each command.
"""
import numpy as np

from experiments.g1_forward_navigation import wrap


class ContinuousNavigation:
    def __init__(self, initial_command, forward_speed=.24):
        self.command = np.asarray(initial_command, dtype=float).copy()
        if self.command.shape != (3,) or not np.isfinite(self.command).all():
            raise ValueError('Finite three-dimensional handoff command required')
        self.forward_speed = float(forward_speed)
        if not .12 <= self.forward_speed <= .30:
            raise ValueError('Loaded review walking speed must be in [.12, .30]')
        self.phase = 'turn_to_receiver'
        self.lateral_velocity = 0.
        self.lateral_integral = 0.

    def update(self, root_xy, yaw, carton_xy, receiver_xy, *, ready, body_velocity):
        root, carton, receiver = (np.asarray(v, dtype=float)
                                   for v in (root_xy, carton_xy, receiver_xy))
        if not np.isfinite([*root, yaw, *carton, *receiver, *body_velocity]).all():
            raise ValueError('Finite actual pose and velocity required')
        c, s = np.cos(yaw), np.sin(yaw)
        local_rotation = np.array([[c, s], [-s, c]])
        offset = local_rotation @ (carton-root)
        to_goal = receiver-root
        heading = np.arctan2(to_goal[1], to_goal[0])-np.arcsin(
            np.clip(offset[1]/max(np.linalg.norm(to_goal), .1), -.8, .8))
        error = wrap(heading-yaw)
        local_goal = local_rotation @ (receiver-carton)
        angle = abs(np.rad2deg(error))
        self.phase = 'forward_carry' if angle < 7. else 'turn_to_receiver'

        # Smoothly join translation to the final portion of the existing turn.
        # A nonzero turn/forward command is maintained through the transition,
        # without a timed stand phase between the two.
        u = float(np.clip((20.-angle)/15., 0., 1.))
        blend = u*u*(3.-2.*u)
        target = np.zeros(3)
        target[2] = np.clip(.9*error, -.34, .08)
        approach_speed = np.clip(.8*local_goal[0], 0., self.forward_speed)
        if local_goal[0] > .04:
            approach_speed = max(.085, approach_speed)
        target[0] = blend*approach_speed
        self.lateral_velocity += (.02/.62)*(float(body_velocity[1])-self.lateral_velocity)
        if ready and angle < 10.:
            self.lateral_integral = np.clip(
                self.lateral_integral-.3*self.lateral_velocity*.02, -.035, .035)
            target[1] = np.clip(-self.lateral_velocity+self.lateral_integral, -.035, .035)
        else:
            self.lateral_integral = 0.
        if not ready:
            target[:] = 0.
        # 50 Hz command slew: .18 m/s² forward, .075 m/s² sideways,
        # .6 rad/s² yaw. These are controller commands, not measured speeds.
        increment = np.array([.0036, .0015, .012])
        self.command += np.clip(target-self.command, -increment, increment)
        return self.command.copy(), dict(navigation_phase=self.phase,
            root_xy=root.tolist(), carton_xy=carton.tolist(), heading_rad=float(yaw),
            target_heading_rad=float(heading), heading_error_deg=float(np.rad2deg(error)),
            forward_blend=blend, forward_command_limit_m_s=self.forward_speed,
            drift_compensation=True, filtered_lateral_velocity_m_s=self.lateral_velocity,
            local_receiver_error_m=local_goal.tolist())
