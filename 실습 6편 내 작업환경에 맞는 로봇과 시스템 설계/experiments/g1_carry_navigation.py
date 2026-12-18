"""Bounded offline teacher navigation. No robot/object state mutation."""
import numpy as np


def cargo_velocity(error, integral, *, ready, dt=.02):
    error = np.asarray(error, dtype=float)
    integral = np.asarray(integral, dtype=float).copy()
    if error.shape != (2,) or integral.shape != (2,) or not np.isfinite([error, integral]).all():
        raise ValueError('Finite planar feedback required')
    if not 0 < dt <= .05:
        raise ValueError('Teacher control dt outside expected range')
    if not ready:
        return np.zeros(2), np.zeros(2)
    integral = np.clip(integral + .12*error*dt, -.10, .10)
    integral[np.abs(error) < .025] *= .9
    # The original command contract permits forward and lateral motion.
    # Clear accumulated forward motion when the target is behind the robot.
    if error[0] <= 0:
        integral[0] = min(0., integral[0])
    velocity = np.clip(np.array([.75, .65])*error + integral, [0., -.08], [.15, .08])
    return velocity, integral
