"""Homie v2 deployment adapted from Arena's official observation/control contract.

The lower body executes the two official ONNX networks at 50 Hz. Upper targets
must identify their source separately (GR00T, IK, or hold). No Pink teleop claim.
"""
import sys
import time
from collections import deque
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from isaacsim.core.utils.types import ArticulationAction
sys.path.insert(0,'/factory/.runtime_deps/onnx')
import onnxruntime as ort


class Homie:
    def __init__(self,robot,emit):
        self.robot=robot;self.emit=emit;self.tick=0;self.command=np.zeros(3);self.height=.74;self.rpy=np.zeros(3)
        self.upper_gravity_compensation=False;self.gravity_blend=0.
        order=yaml.safe_load(Path('/factory/configs/g1_joint_order.yaml').read_text())
        self.names=sorted(order,key=order.get)
        self.indices=np.array([robot.get_dof_index(n) for n in self.names])
        self.body=np.array([i for i,n in enumerate(self.names) if '_hand_' not in n])
        self.defaults=np.zeros(43);self.defaults[:15]=[-.1,0,0,.3,-.2,0]*2+[0,0,0]
        self.target=self.defaults.copy();self.action=np.zeros(15,dtype=np.float32)
        self.history=deque([np.zeros(86,np.float32) for _ in range(6)],maxlen=6)
        opts=ort.SessionOptions();opts.intra_op_num_threads=2
        self.models=[ort.InferenceSession('/factory/models/g1_homie/'+name+'.onnx',sess_options=opts,providers=['CPUExecutionProvider']) for name in ['stand','walk']]
        self.kp=[];self.kd=[];self.limits=[]
        for name in self.names:
            if '_hip_' in name:values=(150,2,88)
            elif '_knee_' in name:values=(300,4,139)
            elif '_ankle_' in name:values=(40,2,50)
            elif 'waist_' in name:values=(250,5,88 if 'yaw' in name else 50)
            elif '_shoulder_' in name:values=(40,2,25) if 'yaw' in name else (100,5,25)
            elif '_elbow_' in name:values=(40,2,25)
            elif '_wrist_' in name:values=(20,2,25 if 'roll' in name else 5)
            else:values=(4,.5,5)
            self.kp.append(values[0]);self.kd.append(values[1]);self.limits.append(values[2])
        self.kp=np.array(self.kp);self.kd=np.array(self.kd);self.limits=np.array(self.limits)
        robot.get_articulation_controller().set_gains(np.zeros(43),np.zeros(43))
        robot.set_joint_positions(self.defaults,joint_indices=self.indices)
        robot.set_joint_velocities(np.zeros(43))
        emit('g1_wbc_loaded',policy='official Arena Homie v2 stand/walk ONNX',policy_dt=.02,
             observation_dim=516,body_joint_order=[self.names[i] for i in self.body],upper_control='hold')

    def update(self):
        q=self.robot.get_joint_positions()[self.indices];qd=self.robot.get_joint_velocities()[self.indices]
        pos,quat=self.robot.get_world_pose();rot=Rotation.from_quat(quat[[1,2,3,0]])
        if self.tick%4==0:
            obs=np.concatenate([self.command*[2,2,.5],[self.height],self.rpy,
                rot.inv().apply(self.robot.get_angular_velocity())*.5,rot.inv().apply([0,0,-1]),
                q[self.body]-self.defaults[self.body],qd[self.body]*.05,self.action]).astype(np.float32)
            assert obs.shape==(86,)
            self.history.append(obs);model=self.models[int(np.linalg.norm(self.command)>=.05)]
            started=time.perf_counter()
            self.action=model.run(None,{model.get_inputs()[0].name:np.concatenate(self.history)[None]})[0][0]
            self.inference_ms=(time.perf_counter()-started)*1000
            self.target[:15]=self.defaults[:15]+.25*self.action
        gravity=np.zeros(43)
        if self.upper_gravity_compensation:
            # Floating-base Tensor API prepends a 6D root wrench. Do not use
            # the legacy wrapper's joint indexing for this 49-element vector.
            raw=np.asarray(self.robot._articulation_view._physics_view.get_gravity_compensation_forces()[0])
            if raw.shape!=(49,):raise RuntimeError(f'Unexpected G1 gravity vector: {raw.shape}')
            self.gravity_blend=min(1.,self.gravity_blend+.005)
            gravity[15:]=raw[6:][self.indices][15:]*self.gravity_blend
        torque=np.clip(self.kp*(self.target-q)-self.kd*qd+gravity,-self.limits,self.limits)
        self.robot.apply_action(ArticulationAction(joint_efforts=torque,joint_indices=self.indices))
        if self.tick%20==0:
            self.emit('g1_wbc_control',position=pos.tolist(),command=self.command.tolist(),policy_output=self.action.tolist(),
                      inference_ms=self.inference_ms,inference_device='CPU',
                      upper_joint_targets=self.target[15:].tolist(),upper_joint_actual=q[15:].tolist(),
                      joint_torque=torque.tolist(),upper_gravity_compensation_Nm=gravity[15:].tolist(),upper_control='hold' if np.allclose(self.target[15:],0) else 'separately supplied targets')
        self.tick+=1
        return bool(pos[2]>.45 and rot.inv().apply([0,0,-1])[2]<-.5)
