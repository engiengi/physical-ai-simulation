"""Traditional dual-palm contact recovery over learned Homie locomotion.

This is not GR00T success. Optional temporary attachment is explicitly logged.
USD kinematic IK uses measured state and drives only upper joint targets.
"""
import numpy as np
from scipy.spatial.transform import Rotation


class G1Recovery:
    def __init__(self,policy,advance,emit,allow_assist=False):
        self.policy=policy;self.robot=policy.robot;self.advance=advance;self.emit=emit
        self.view=self.robot._articulation_view
        self.palms=[self.view.get_body_index(side+'_hand_palm_link') for side in ['left','right']]
        self.arm_names=[[side+'_'+j+'_joint' for j in ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw']] for side in ['left','right']]
        self.arm_indices=[np.array([self.robot.get_dof_index(n) for n in names]) for names in self.arm_names]
        self.target_indices=[np.array([policy.names.index(n) for n in names]) for names in self.arm_names]
        self.limits=self.view.get_dof_limits()[0]
        self.hold_xy=None;self.hold_yaw=np.pi/2
        import omni.usd
        from factory.g1_arm_kinematics import G1ArmKinematics
        self.kinematics=G1ArmKinematics(omni.usd.get_context().get_stage(),self.robot,emit)
        from factory.grasp_geometry import HandGeometry
        self.hand_geometry=HandGeometry(omni.usd.get_context().get_stage(),self.robot)
        self.product=None;self.right_relative=None;self.left_relative=None;self.box_heading=None;self.grasp_orientations=None
        self.assist=None
        if allow_assist:
            from factory.grasp_assist import GraspAssist
            self.assist=GraspAssist(omni.usd.get_context().get_stage(),self.robot,emit)
        policy.command[:]=0;policy.rpy[:]=0;policy.height=.74
        policy.upper_gravity_compensation=True
        emit('g1_upper_gravity_compensation',source='PhysX inverse dynamics; upper joints only; root wrench excluded',learned_lower_body_unchanged=True)
        for i,name in enumerate(policy.names):
            if '_hand_' in name:policy.target[i]=0.
        emit('g1_recovery_initialized',finger_command='open neutral',temporary_assist_allowed=allow_assist,
             groot_success=False)

    def palm_states(self):return self.view._physics_view.get_link_transforms()[0,self.palms]

    def ik(self,targets,rotation):
        self.ik_errors=[];self.resolved_targets=[]
        for k in range(2):
            position=targets[k];orientation=rotation*Rotation.from_euler('x',-np.pi/3 if k==0 else np.pi/3)
            if self.grasp_orientations is not None and self.grasp_orientations[k] is not None:
                orientation=self.grasp_orientations[k]
            if self.right_relative is not None and self.assist and self.assist.joint:
                desired_box=rotation*self.box_heading
                orientation=desired_box*(self.left_relative if k==0 else self.right_relative[1])
                if k==1:
                    box,q=self.product.get_world_pose();R=Rotation.from_quat(q[[1,2,3,0]])
                    position=box+R.apply(self.right_relative[0])
            self.resolved_targets.append(np.asarray(position).copy())
            target,error=self.kinematics.solve(k,position,orientation,orientation_weight=.03 if k==1 and self.assist and self.assist.joint else .1)
            previous=self.policy.target[self.target_indices[k]]
            limit=(.01 if k==0 else .02) if self.assist and self.assist.joint else .03
            self.policy.target[self.target_indices[k]]=previous+np.clip(target-previous,-limit,limit)
            self.ik_errors.append(error)

    def move_palms(self,targets,seconds,phase,rotation=None):
        if rotation is None:rotation=Rotation.from_euler('z',np.pi/2)
        start=self.palm_states()[:,:3].copy();targets=np.asarray(targets)
        self.emit('g1_recovery_phase',phase=phase,targets=targets.tolist(),upper_control='traditional Jacobian IK',lower_control='learned Homie')
        for step in range(round(seconds/.02)):
            t=min(1.,(step+1)/(seconds/.02)*1.4);alpha=.5-.5*np.cos(np.pi*t)
            if self.hold_xy is not None:
                pos,quat=self.robot.get_world_pose();rot=Rotation.from_quat(quat[[1,2,3,0]])
                local=rot.inv().apply(np.r_[self.hold_xy-pos[:2],0.])
                cmd=np.zeros(3)
                if np.linalg.norm(local[:2])>.035:
                    cmd[:2]=np.clip(local[:2],-.15,.15)
                    if np.linalg.norm(cmd[:2])<.07:cmd[:2]=local[:2]/np.linalg.norm(local[:2])*.07
                angle=(self.hold_yaw-rot.as_euler('xyz')[2]+np.pi)%(2*np.pi)-np.pi
                cmd[2]=np.clip(angle,-.35,.35) if abs(angle)>.06 else 0.
                self.policy.command=cmd
            self.ik((1-alpha)*start+alpha*targets,rotation);self.advance(.02,phase)
            if self.assist and self.assist.broken:raise RuntimeError('Temporary grasp constraint broke during '+phase)
        if self.product is not None:self.emit('g1_visual_hand_gap',phase=phase,**self.hand_geometry.measure(self.product))
        actual=self.palm_states()[:,:3];errors=np.linalg.norm(actual-np.asarray(self.resolved_targets),axis=1)
        self.emit('g1_recovery_tracking',phase=phase,actual=actual.tolist(),resolved_targets=np.asarray(self.resolved_targets).tolist(),errors_m=errors.tolist(),predicted_errors_m=self.ik_errors,joint_targets=self.policy.target.tolist(),joint_actual=self.robot.get_joint_positions()[self.policy.indices].tolist())
        return errors

    def navigate(self,xy,yaw,seconds,phase,carry=None,rotate_only=False):
        progress_anchor=self.robot.get_world_pose()[0][:2].copy();boost_until=-1;recoveries=0
        for tick in range(round(seconds/.02)):
            pos,quat=self.robot.get_world_pose();rot=Rotation.from_quat(quat[[1,2,3,0]])
            err=np.r_[np.asarray(xy)-pos[:2],0];local=rot.inv().apply(err)
            angle=(yaw-rot.as_euler('xyz')[2]+np.pi)%(2*np.pi)-np.pi
            linear=np.clip(local*.8,[-.18,-.12,0],[.18,.12,0])
            if tick and tick%100==0:
                displacement=float(np.linalg.norm(pos[:2]-progress_anchor));progress_anchor=pos[:2].copy()
                if displacement<.01 and np.linalg.norm(err)>.15 and abs(angle)<.20 and not rotate_only and recoveries<2:
                    recoveries+=1;boost_until=tick+150
                    self.emit('g1_navigation_stall_recovery',phase=phase,attempt=recoveries,
                              measured_displacement_m=displacement,window_s=2.,boost_duration_s=3.,
                              maximum_linear_command_m_s=.28,object_pose_commanded=False)
            if tick<boost_until:
                linear[:2]=np.clip(local[:2]*1.2,[-.28,-.16],[.28,.16])
            if np.linalg.norm(local[:2])>.035 and np.linalg.norm(linear[:2])<.065:
                linear[:2]=.065*local[:2]/np.linalg.norm(local[:2])
            if abs(angle)>.4 or (rotate_only and np.linalg.norm(err)<.20):linear[:2]=0.  # Turn first; avoid backward/sideways turning deadlock.
            self.policy.command=np.array([linear[0],linear[1],np.clip(angle,-.35,.35) if abs(angle)>.06 else 0.])
            if carry is not None:
                rotation=Rotation.from_euler('z',rot.as_euler('xyz')[2])
                targets=[pos+rotation.apply(offset) for offset in carry]
                self.ik(targets,rotation)
            self.advance(.02,phase)
            if carry is not None and tick%50==0 and self.product is not None:
                self.emit('g1_visual_hand_gap',phase=phase,**self.hand_geometry.measure(self.product))
            position_tolerance=.20 if rotate_only else (.035 if phase in ['approach_rack','return_to_pregrasp'] else .07)
            if np.linalg.norm(err)<position_tolerance and abs(angle)<.06:break
        self.policy.command[:]=0
        self.hold_xy=np.array(xy);self.hold_yaw=yaw
        position,orientation=self.robot.get_world_pose();error=float(np.linalg.norm(position[:2]-xy))
        actual_yaw=Rotation.from_quat(orientation[[1,2,3,0]]).as_euler('xyz')[2]
        yaw_error=float(abs((yaw-actual_yaw+np.pi)%(2*np.pi)-np.pi))
        self.emit('g1_navigation_check',phase=phase,position=position.tolist(),target=list(xy),position_error_m=error,yaw_error_rad=yaw_error,rotate_only=rotate_only)
        if error>(.25 if rotate_only else .12) or yaw_error>.20:raise RuntimeError('G1 navigation did not reach '+phase)

    def grasp(self,product):
        self.product=product
        self.navigate([-3.85,-.02],np.pi/2,10.,'approach_rack')
        pos=product.get_world_pose()[0].copy();center=pos+[0,-.03,.085]
        targets=[center+[-.23,0,0],center+[.23,0,0]]
        above=np.asarray(targets)+[0,0,.10]
        outside=above.copy();outside[:,1]=.05
        self.move_palms(outside,3.,'raise_before_shelf')
        self.move_palms(above,3.,'hands_approach')
        self.move_palms(targets,2.,'lower_to_carton')
        if self.assist:
            # Approach each measured surface incrementally. Stop that hand as soon
            # as it arrives; a fixed closing trajectory pushed cartons off the shelf.
            self.grasp_orientations=[Rotation.from_quat(row[3:]) for row in self.palm_states()];attached=False
            targets=self.palm_states()[:,:3].copy()
            self.policy.command[:]=0
            self.emit('g1_recovery_phase',phase='measured_surface_clamp',upper_control='closed-loop visible geometry IK',lower_control='learned Homie')
            for tick in range(500):
                if product.get_world_pose()[0][2]<1.08:
                    self.emit('g1_grasp_rejected',reason='carton left shelf; no floor teleport recovery')
                    return False
                gaps=self.hand_geometry.measure(product)
                if all(row['gap_m']<=.006 for row in gaps.values()):
                    attached=self.assist.close(product)
                    if attached:break
                states=self.palm_states()
                for k,side in enumerate(['left','right']):
                    row=gaps[side];delta=np.asarray(row['box_point'])-row['hand_point']
                    if row['gap_m']>.004:
                        targets[k]+=delta*min(.003,row['gap_m']-.003)/row['gap_m']
                        lag=targets[k]-states[k,:3];length=np.linalg.norm(lag)
                        if length>.03:targets[k]=states[k,:3]+lag*.03/length
                    else:targets[k]=states[k,:3]
                self.ik(targets,Rotation.from_euler('z',np.pi/2));self.advance(.02,'measured_surface_clamp')
                if tick%25==0:self.emit('g1_visual_hand_gap',phase='measured_surface_clamp',**gaps)
            self.grasp_orientations=None
            self.emit('g1_visual_hand_gap',phase='palm_clamp',**self.hand_geometry.measure(product))
            if not attached:return False
            targets=self.palm_states()[:,:3].copy()
            box,q=product.get_world_pose();R=Rotation.from_quat(q[[1,2,3,0]])
            left,right=self.palm_states()
            self.left_relative=R.inv()*Rotation.from_quat(left[3:])
            self.box_heading=Rotation.from_euler('z',-np.pi/2)*R
            self.right_relative=(R.inv().apply(right[:3]-box),R.inv()*Rotation.from_quat(right[3:]))
            self.emit('g1_bimanual_tracking',source='simulator carton pose and measured right-palm offset',learned_policy=False)
        else:
            targets=[center+[-.128,0,0],center+[.128,0,0]]
            self.move_palms(targets,2.,'palm_clamp')
        self.policy.height=.74
        self.move_palms(np.asarray(targets)+[0,-.10 if self.assist else 0,.10 if self.assist else .20],6.,'rack_lift')
        if self.assist:
            import itertools
            corners=np.array(list(itertools.product([-.08,.08],[-.035,.035],[0,.11])))
            for attempt in range(3):
                box,q=product.get_world_pose();minimum_z=float((box+Rotation.from_quat(q[[1,2,3,0]]).apply(corners))[:,2].min())
                self.emit('g1_rack_clearance',minimum_box_z=minimum_z,required_z=1.230163,attempt=attempt)
                if minimum_z>1.230163:break
                if attempt==2:return False
                self.move_palms(np.asarray(targets)+[0,-.12,.22+.05*attempt],5.,'rack_clearance_lift')
        actual=product.get_world_pose()[0];rise=float(actual[2]-pos[2])
        self.emit('g1_contact_grasp_check',rise_m=rise,position=actual.tolist(),groot_success=False,
                  object_attached=bool(self.assist and self.assist.used),pure_contact_grasp=not bool(self.assist and self.assist.used))
        return (rise>.03 and self.assist.check(product)) if self.assist else rise>.12

    def supply(self,product):
        # Return from an arbitrary learned-policy posture by actual joint control.
        # Do not reset articulation state or move the product to a saved pose.
        start=self.robot.get_joint_positions()[self.policy.indices][15:].copy()
        self.emit('g1_recovery_phase',phase='neutralize_arms',control_source='traditional joint target interpolation')
        for i in range(100):
            alpha=.5-.5*np.cos(np.pi*(i+1)/100)
            self.policy.target[15:]=(1-alpha)*start
            self.advance(.02,'neutralize_arms')
        q=self.robot.get_joint_positions()
        self.kinematics.last=[q[index].copy() for index in self.kinematics.indices]
        self.navigate([-3.85,-.35],np.pi/2,10.,'return_to_pregrasp')
        self.advance(.5,'pregrasp_settle')
        if not self.grasp(product):return False
        carry=np.array([[.35,.128,.35],[.35,-.128,.35]])
        pos,quat=self.robot.get_world_pose();rotation=Rotation.from_quat(quat[[1,2,3,0]])
        # Keep the measured high grasp posture while physically stepping back.
        # Lowering/tucking beside the shelf previously swept the carton into its rim.
        heading=Rotation.from_euler('z',rotation.as_euler('xyz')[2])
        raised_carry=np.array([heading.inv().apply(p-pos) for p in self.palm_states()[:,:3]])
        self.navigate([-3.85,-.80],np.pi/2,20.,'withdraw_from_rack',raised_carry)
        box,q=product.get_world_pose()
        import itertools
        corners=np.array(list(itertools.product([-.08,.08],[-.035,.035],[0,.11])))
        forward=float((box+Rotation.from_quat(q[[1,2,3,0]]).apply(corners))[:,1].max())
        self.emit('g1_shelf_exit_check',maximum_box_y=forward,required_maximum_y=.20)
        if forward>=.20:return False
        pos,quat=self.robot.get_world_pose();rotation=Rotation.from_quat(quat[[1,2,3,0]])
        self.move_palms([pos+rotation.apply(o) for o in carry],8.,'carry_pose',rotation)
        heading=float(np.arctan2(-1.50-pos[1],-2.55-pos[0]))
        self.navigate([-3.85,-.80],heading,30.,'turn_to_aisle',carry,rotate_only=True)
        self.navigate([-2.55,-1.50],heading,24.,'walk_to_conveyor',carry)
        self.navigate([-2.55,-1.50],-np.pi/2,16.,'carry_to_conveyor',carry)
        rotation=Rotation.from_euler('z',-np.pi/2)
        center=np.array([-2.55,-1.975,.771307+.055+.02])
        targets=[center+rotation.apply([0,.128,0]),center+rotation.apply([0,-.128,0])]
        self.move_palms(targets,8.,'lower_to_conveyor',rotation)
        if self.assist:self.assist.open()
        targets=[center+rotation.apply([0,.25,0]),center+rotation.apply([0,-.25,0])]
        self.move_palms(targets,2.,'release_to_conveyor',rotation)
        if self.assist:
            for attempt in range(3):
                if self.assist.restore_collisions(product):break
                if attempt==2:return False
                self.move_palms(targets,1.,'release_clearance',rotation)
        self.policy.command[:]=0
        self.advance(1.,'supply_settle')
        pos=product.get_world_pose()[0];speed=float(np.linalg.norm(product.get_linear_velocity()))
        from factory.conveyor_guides import feed_geometry
        carton_q=product.get_world_pose()[1]
        carton_yaw=Rotation.from_quat(carton_q[[1,2,3,0]]).as_euler('xyz')[2]
        orientation_ok=abs(carton_yaw)<np.deg2rad(20)
        success=bool(orientation_ok and -2.8<pos[0]<-2.2 and abs(pos[1]+2.)<.20 and abs(pos[2]-.771307)<.025 and speed<.03 and feed_geometry(product))
        self.emit('g1_supply_check',success=success,carton_yaw_degrees=float(np.rad2deg(carton_yaw)),orientation_ok=bool(orientation_ok),position=pos.tolist(),speed_m_s=speed,groot_success=False,
                  upper_control='traditional IK',lower_control='learned Homie',temporary_grasp_assist_used=bool(self.assist and self.assist.used))
        return success
