"""Offline corrective demonstrations only. Never a deployed GR00T fallback.

Measured palm IK drives the same Homie/PD stack as the learned policy. No
attachments, object pose writes, collision changes or gravity compensation.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from factory.g1_arm_kinematics import G1ArmKinematics


class ReleaseTeacher:
    def __init__(self, stage, robot, product, controller, last_action, receiver,
                 source_rotation, variant, emit, options):
        self.robot=robot; self.product=product; self.controller=controller; self.emit=emit
        self.receiver=np.asarray(receiver);self.source_rotation=source_rotation;self.variant=variant
        self.ik=G1ArmKinematics(stage,robot,emit)
        self.action=np.asarray(last_action).copy()
        self.action[43:46]=0.; self.action[47:50]=0.
        self.fingers=np.array([i for i,n in enumerate(robot.dof_names) if '_hand_' in n])
        self.finger_start=self.action[self.fingers].copy()
        palms=robot._articulation_view._physics_view.get_link_transforms()[0,self.ik.palms]
        # Preserve the existing commanded grasp preload at teacher handover.
        # Replacing it by measured joint angles removes contact force immediately.
        commanded=[self.ik.forward(k,self.action[index]) for k,index in enumerate(self.ik.indices)]
        self.ik.last=[self.action[index].copy() for index in self.ik.indices]
        self.starts=np.asarray([t[:3,3] for t in commanded])
        self.rotations=[Rotation.from_matrix(t[:3,:3]) for t in commanded]
        pos,q=product.get_world_pose()
        rotation=Rotation.from_quat(q[[1,2,3,0]])
        if variant=='open_cut_top':rotation=rotation*source_rotation.inv()
        corners=np.array([[x,y,z] for x in [-.1,.1] for y in [-.1,.1] for z in [-.1,.1]])
        bottom=(rotation.apply(corners)+pos)[:,2].min()
        self.shift=np.array([0.,0.,receiver[2]+.006-bottom])
        self.shift[:2]=np.clip(np.asarray(receiver[:2])-pos[:2],-.06,.06)
        separation=self.starts[0]-self.starts[1];separation[2]=0
        separation/=max(np.linalg.norm(separation),.001)
        self.outward=np.asarray([separation,-separation])
        self.lower_steps=int(options.get('lower_seconds',5.)*50)
        self.settle_steps=50;self.release_steps=100;self.total_steps=self.lower_steps+300
        self.feedback_z=0.;self.release_start=None;self.corners=corners
        self.emit('offline_release_teacher_start',initial_carton=pos.tolist(),initial_palms=self.starts.tolist(),
                  measured_palms=palms[:,:3].tolist(),grasp_preload_preserved=True,
                  lowering_shift=self.shift.tolist(),lower_steps=self.lower_steps,
                  control='offline dual palm IK; existing learned Homie and unchanged PD',
                  autonomous_GR00T_success=False,object_pose_writes=False,attachments=False)

    def action_at(self,step):
        alpha=np.clip((step+1)/self.lower_steps,0,1);alpha=.5-.5*np.cos(np.pi*alpha)
        pos,q=self.product.get_world_pose();rotation=Rotation.from_quat(q[[1,2,3,0]])
        if self.variant=='open_cut_top':rotation=rotation*self.source_rotation.inv()
        bottom=float((rotation.apply(self.corners)+pos)[:,2].min())
        if step>=self.lower_steps and self.release_start is None:
            if bottom<self.receiver[2]+.025:self.release_start=step
            else:self.feedback_z=max(-.18,self.feedback_z-.0015)
        release=0. if self.release_start is None else np.clip((step-self.release_start)/self.release_steps,0,1)
        targets=self.starts+alpha*self.shift+release*.18*self.outward
        targets[:,2]+=self.feedback_z
        targets[:,2]+=release*.04
        errors=[]
        for k in range(2):
            angles,error=self.ik.solve(k,targets[k],self.rotations[k])
            indices=self.ik.indices[k]
            self.action[indices]+=np.clip(angles-self.action[indices],-.025,.025)
            errors.append(error)
        self.action[self.fingers]=(1-release)*self.finger_start
        if step%25==0:self.emit('offline_release_teacher_step',step=step,phase='lower' if alpha<1 else ('settle' if release==0 else 'release'),
                               targets=targets.tolist(),ik_errors_m=errors,release_fraction=float(release),
                               measured_bottom_z=bottom,feedback_lowering_m=self.feedback_z)
        return self.action.copy()
