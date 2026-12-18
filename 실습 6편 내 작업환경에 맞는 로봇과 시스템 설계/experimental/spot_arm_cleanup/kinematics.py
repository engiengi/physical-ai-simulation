"""Spot arm chain from the official USD joint frames; metres and radians."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

ARM=['arm0_sh0','arm0_sh1','arm0_el0','arm0_el1','arm0_wr0','arm0_wr1']
LOW=np.array([-2.61799,-3.14159,0.,-2.79253,-1.83260,-2.87989])
HIGH=np.array([3.14159,.523599,3.14159,2.79253,1.83260,2.87979])
# Pinch-space reference, not the centre line of the wrist housing. The fixed
# jaw tip lies near local z=-0.033 m. A +0.020 m offset provides clearance on
# both sides of a selected top surface during a vertical approach. Calibrated
# from the shipped gripper geometry and physical contact-point diagnostics.
TCP=np.array([.19,0.,.020])

def rot(axis,q):return Rotation.from_rotvec(np.eye(3)['xyz'.index(axis)]*q).as_matrix()

def fk(q):
    p=np.array([.292,0.,.188]);r=np.eye(3)
    for i,(axis,shift) in enumerate(zip('zyyxyx',[[0,0,0],[0,0,0],[.3385,0,0],[.4033,0,.075],[0,0,0],[0,0,0]])):
        p=p+r@np.array(shift);r=r@rot(axis,q[i])
    return p+r@TCP,r

def solve(target,orientation,start,orientation_weight=.20):
    target=np.asarray(target);orientation=np.asarray(orientation)
    def residual(q):
        p,r=fk(q)
        return np.r_[(p-target),orientation_weight*Rotation.from_matrix(orientation@r.T).as_rotvec()]
    seeds=[start,[0,-.8,1.5,0,.8,0],[0,-2.,2.5,0,1.,0],[2.4,-1.3,2.5,0,.3,0],[-2.4,-1.3,2.5,0,.3,0]]
    best=None
    for seed in seeds:
        fit=least_squares(residual,np.clip(seed,LOW+1e-5,HIGH-1e-5),bounds=(LOW,HIGH),max_nfev=85)
        score=np.linalg.norm(residual(fit.x))
        if best is None or score<best[0]:best=(score,fit.x)
        if score<.001:break
    p,r=fk(best[1])
    return best[1],float(np.linalg.norm(p-target)),float(np.linalg.norm(Rotation.from_matrix(orientation@r.T).as_rotvec()))
