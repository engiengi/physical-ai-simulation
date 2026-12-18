"""Pure numerical contracts for fresh, privileged-expert demonstrations."""
import numpy as np
from scipy.spatial.transform import Rotation


def upright_rotation(rotation, source_rotation):
    """Absolute upright orientation preserving yaw; never an incremental gain."""
    up=(rotation*source_rotation.inv()).apply([0.,0.,1.])
    angle=float(np.arccos(np.clip(up[2],-1.,1.)))
    if angle>np.deg2rad(30.):raise ValueError('Held carton is outside the safe levelling range')
    axis=np.cross(up,[0.,0.,1.]);length=float(np.linalg.norm(axis))
    correction=Rotation.identity() if length<1e-10 else Rotation.from_rotvec(axis/length*angle)
    return correction*rotation


def checked_size(value):
    size = np.asarray(value, dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size < .19-1e-10) or np.any(size > .21+1e-10):
        raise ValueError('Initial teacher study permits 190–210 mm carton dimensions only')
    return size


def contact_size_offset(local_position, size):
    scale=checked_size(size)/.2
    if not np.allclose(scale,scale[0]):
        raise ValueError('Anisotropic scaling requires an audited local-axis mapping')
    surface=np.clip(np.asarray(local_position,dtype=float),-.1,.1)
    # The two palms load opposite side faces. Hand dimensions stay unchanged;
    # compensate the change in the box's half-width, not the palm-centre width.
    surface[1]=np.copysign(.1,surface[1])
    return surface*(scale-1.)


def reference_hand_target(reference_hand, reference_object, initial_object, size,
                          reference_object_at_step=None):
    """Reference approach/lift style, with grasp offsets adapted to actual size.

    This target is only a command to IK. Every sample must be physically executed
    and quality checked. No generated observation or trajectory is training data.
    """
    # Initial pose defines where the whole demonstration starts. The CURRENT
    # reference object pose defines the size-dependent contact offset. Using
    # the initial frame for both made both palms shift to the same side after
    # the carton had been extracted and rotated.
    current=reference_object if reference_object_at_step is None else reference_object_at_step
    local=np.linalg.inv(current)@reference_hand
    adjusted=reference_hand.copy()
    adjusted[:3,3]+=current[:3,:3]@contact_size_offset(local[:3,3],size)
    return initial_object @ (np.linalg.inv(reference_object)@adjusted)


class ArrivalLatch:
    """Once deceleration starts, a threshold crossing cannot restart walking."""
    def __init__(self, consecutive=10):
        self.consecutive = consecutive
        self.count = 0
        self.latched = False

    def update(self, reached):
        self.count = self.count + 1 if reached else 0
        self.latched = self.latched or self.count >= self.consecutive
        return self.latched


def collection_conditions(count=40, seed=73117):
    """Deterministic independent reset conditions, shared across both box types."""
    rng = np.random.default_rng(seed)
    conditions = []
    for index in range(count):
        xy = rng.uniform(-.005, .005, 2)
        yaw = rng.uniform(-.5, .5)
        scale = float(rng.choice([.99, 1., 1.01]))
        conditions.append(dict(condition_id=f'condition_{index:03d}',
            delta_xy_m=xy.tolist(), delta_yaw_deg=float(yaw), carton_size_m=[.2*scale]*3))
    return conditions


def collection_target_met(counts, size_counts):
    """Do not reach 40+40 using only the easiest carton size."""
    return all(counts.get(v,0)>=40 and all(size_counts.get(v,{}).get(k,0)>=8
        for k in ('198','200','202')) for v in ('normal','open_cut_top'))
