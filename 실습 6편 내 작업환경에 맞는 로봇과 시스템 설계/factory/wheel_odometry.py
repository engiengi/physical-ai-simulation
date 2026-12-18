"""Differential-drive encoder integration; no simulator pose or commanded speed input."""
import math
import numpy as np


class WheelOdometry:
    def __init__(self, initial_xy_yaw=(0., 0., 0.), radius=.08, separation=.53):
        self.pose = np.asarray(initial_xy_yaw, dtype=float).copy()
        self.radius, self.separation = radius, separation
        self.previous = None
        self.previous_time = None
        self.velocity = np.zeros(2)
        self.distance = 0.

    def update(self, joint_positions, timestamp):
        positions = np.asarray(joint_positions, dtype=float)
        if positions.shape != (2,) or not np.isfinite(positions).all():
            raise ValueError('Invalid wheel encoder observation')
        if self.previous is not None:
            dt = timestamp - self.previous_time
            if dt <= 0:
                raise ValueError('Encoder timestamps must increase')
            delta = (positions-self.previous+np.pi) % (2*np.pi)-np.pi
            left, right = self.radius*delta
            distance = (left+right)/2
            turn = (right-left)/self.separation
            # Exact planar SE(2) arc integration, including straight motion.
            scale = np.sinc(turn/(2*np.pi))
            heading = self.pose[2]+turn/2
            self.pose[:2] += distance*scale*np.array([math.cos(heading), math.sin(heading)])
            self.pose[2] = (self.pose[2]+turn+np.pi) % (2*np.pi)-np.pi
            self.velocity[:] = [distance/dt, turn/dt]
            self.distance += abs(distance)
        self.previous = positions.copy()
        self.previous_time = timestamp
        return self.pose.copy(), self.velocity.copy()
