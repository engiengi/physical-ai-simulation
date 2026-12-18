"""Relative geometry in measured body frames, invariant to global rigid motion."""
import numpy as np
from scipy.spatial.transform import Rotation

def relative_position(position,origin,frame_orientation_wxyz):
    q=np.asarray(frame_orientation_wxyz)
    return Rotation.from_quat(q[[1,2,3,0]]).inv().apply(np.asarray(position)-np.asarray(origin))
