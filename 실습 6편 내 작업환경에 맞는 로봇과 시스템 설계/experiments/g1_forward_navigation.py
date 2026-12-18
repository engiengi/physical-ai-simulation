"""Offline loaded navigation: turn, then target zero actual sideways speed."""
import numpy as np


def wrap(angle):
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


class ForwardNavigation:
    def __init__(self, compensate_drift=False):
        self.command = np.zeros(3)
        self.phase = 'turn_to_receiver'
        self.aligned = 0
        self.compensate_drift=compensate_drift
        self.lateral_velocity=0.
        self.lateral_integral=0.

    def update(self, root_xy, yaw, carton_xy, receiver_xy, *, ready, body_velocity=None):
        root = np.asarray(root_xy, dtype=float)
        carton = np.asarray(carton_xy, dtype=float)
        receiver = np.asarray(receiver_xy, dtype=float)
        if not np.isfinite([*root, yaw, *carton, *receiver]).all():
            raise ValueError('Navigation requires finite actual poses')
        c, s = np.cos(yaw), np.sin(yaw)
        local_rotation = np.array([[c, s], [-s, c]])
        offset = local_rotation @ (carton-root)
        to_goal = receiver-root
        # Account for a grasp that is slightly off the robot's centre line.
        heading = np.arctan2(to_goal[1], to_goal[0]) - np.arcsin(
            np.clip(offset[1]/max(np.linalg.norm(to_goal), .1), -.8, .8))
        error = wrap(heading-yaw)
        if self.phase == 'turn_to_receiver':
            self.aligned = self.aligned+1 if abs(error)<np.deg2rad(7.) else 0
            if self.aligned>=15:
                self.phase='forward_carry'
        elif abs(error)>np.deg2rad(16.):
            self.phase='turn_to_receiver'; self.aligned=0
        target=np.zeros(3)
        target[2]=np.clip(.65*error, -.12, .08)
        # Homie switches to walk at command norm .05; retain a useful turn
        # until the heading gate is reached, then reduce smoothly.
        if self.phase=='turn_to_receiver' and abs(error)>np.deg2rad(5.):
            target[2]=np.sign(error)*max(abs(target[2]), .06)
        local_goal=local_rotation@(receiver-carton)
        if self.phase=='forward_carry':
            target[0]=np.clip(.65*local_goal[0], 0., .12)
            if self.compensate_drift and local_goal[0]>.04:
                target[0]=max(.075,target[0])
        if self.compensate_drift:
            if body_velocity is None or not np.isfinite(body_velocity).all():
                raise ValueError('Actual body velocity required for drift compensation')
            self.lateral_velocity+=(.02/.62)*(float(body_velocity[1])-self.lateral_velocity)
            if ready and self.phase=='forward_carry':
                self.lateral_integral=np.clip(self.lateral_integral-.3*self.lateral_velocity*.02,-.035,.035)
                target[1]=np.clip(-self.lateral_velocity+self.lateral_integral,-.035,.035)
            else:self.lateral_integral=0.
        if not ready:
            target[:]=0.
        self.command += np.clip(target-self.command, -.0015, .0015)
        if not self.compensate_drift:self.command[1]=0.
        return self.command.copy(), dict(navigation_phase=self.phase,
            root_xy=root.tolist(), carton_xy=carton.tolist(),
            heading_rad=float(yaw), target_heading_rad=float(heading),
            heading_error_deg=float(np.rad2deg(error)),
            drift_compensation=self.compensate_drift,
            filtered_lateral_velocity_m_s=self.lateral_velocity,
            local_receiver_error_m=local_goal.tolist())
