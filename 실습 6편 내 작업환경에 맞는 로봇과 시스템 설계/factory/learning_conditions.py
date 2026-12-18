"""Explicit episode initialization shared by demonstration and policy evaluation.

Only initialization/lighting, never a runtime action policy. The held-out test
conditions are fixed before training and cannot be used as training episodes.
"""
import numpy as np


class LightingConditions:
    def __init__(self, stage):
        self.lights=[]
        for prim in stage.Traverse():
            attr=prim.GetAttribute('inputs:intensity')
            if attr and attr.HasAuthoredValueOpinion():
                value=attr.Get()
                if isinstance(value,(int,float)):self.lights.append((attr,float(value)))

    def apply(self,scale):
        if not .5<=scale<=1.5:raise ValueError('Lighting outside declared study range')
        for attr,value in self.lights:attr.Set(value*scale)
        return {'scale':scale,'changed_lights':len(self.lights),'method':'scene light intensity, not edited input pixels'}


def episode_pose(config,condition,fixture=None):
    nominal=np.asarray(config['source_position']).copy()
    if fixture:nominal[:2]=fixture['target_xy']
    dx,dy,yaw=condition['offset_m_yaw_rad']
    return nominal+np.array([dx,dy,.1]),np.array([np.cos(yaw/2),0.,0.,np.sin(yaw/2)])
