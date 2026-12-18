"""Rigid frame conversion for the pinned LIBERO Panda policy, not task planning.

LIBERO observation: world grip-site position + right_hand quaternion.
Isaac's default Lula right_gripper has a different origin AND a 180 degree
orientation offset from panda_hand. Use panda_hand FK/IK explicitly instead.
Reference mount/camera profiles were measured separately in the installed
official LIBERO spatial tabletop and object floor tasks. Their world heights
are different; use the profile for the actual transferred task.
"""
import numpy as np
from scipy.spatial.transform import Rotation

class LiberoFrames:
    reference_base=np.array([-.66,0.,.912])
    grip_offset=np.array([0.,0.,.097])

    def __init__(self,base_position,base_quaternion_wxyz,profile='spatial'):
        self.origin=np.asarray(base_position,dtype=float)
        self.rotation=Rotation.from_quat(np.asarray(base_quaternion_wxyz)[[1,2,3,0]])
        self.profile=profile
        if profile=='object':self.reference_base=np.array([-.6,0.,0.])
        elif profile!='spatial':raise ValueError(f'Unknown measured LIBERO profile: {profile}')

    def observation(self,hand_position,hand_rotation):
        hand=Rotation.from_matrix(hand_rotation)
        grip_world=np.asarray(hand_position)+hand.apply(self.grip_offset)
        return (self.reference_base+self.rotation.inv().apply(grip_world-self.origin),
                (self.rotation.inv()*hand).as_quat())

    def external_camera_pose(self):
        position=np.array([.6586131746834771,0.,1.6103500240372424])
        rotation=Rotation.from_matrix(np.array([
            [-7.268184498698815e-8,-.6282664504107425,.7779982437565529],
            [.9999999999999858,7.268184498698815e-8,1.521152659944569e-7],
            [-1.521152659944569e-7,.7779982437565529,.6282664504107283]]))
        if self.profile=='object':
            position=np.array([.8965773716836134,5.216182733499864e-7,.65])
            rotation=Rotation.from_matrix(np.array([
                [-1.7233905013069872e-6,-.5287697435529835,.8487653140297038],
                [.9999999999985034,-7.823149652530503e-7,1.5430955956352577e-6],
                [-1.5194045527300304e-7,.848765314031093,.5287697435535403]]))
        return (self.origin+self.rotation.apply(position-self.reference_base),
                (self.rotation*rotation).as_quat()[[3,0,1,2]])

    def target(self,hand_position,hand_rotation,action,gain=1.):
        hand=Rotation.from_matrix(hand_rotation)
        grip=np.asarray(hand_position)+hand.apply(self.grip_offset)
        # LIBERO OSC delta rotation and translation are expressed in its world
        # frame. Factory Panda is rotated 90 degrees; rotate BOTH vectors back.
        target_grip=grip+self.rotation.apply(np.asarray(action[:3])*.05*gain)
        rotation=Rotation.from_rotvec(self.rotation.apply(np.asarray(action[3:6])*.5*gain))*hand
        return target_grip-rotation.apply(self.grip_offset),rotation.as_quat()[[3,0,1,2]]
