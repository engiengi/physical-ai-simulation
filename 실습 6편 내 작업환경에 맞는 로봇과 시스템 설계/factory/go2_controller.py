"""Independent official Go2 RL loop, called by the shared 200 Hz physics clock."""
import numpy as np
import time
import torch
from scipy.spatial.transform import Rotation
from isaacsim.core.utils.types import ArticulationAction


class Go2Patrol:
    def __init__(self,robot,emit,cruise_speed=1.6,waypoints=None,motion_profile=None,localization=None,backend='torchscript',localization_pending=False):
        self.robot=robot;self.emit=emit;self.tick=0;self.waypoint=0;self.fallen=False
        self.cruise_speed=float(cruise_speed)
        self.motion_profile=motion_profile
        self.localization=localization
        self.route_planner=None
        if not 0 < self.cruise_speed <= 2.:raise ValueError('Go2 cruise command must be in (0, 2] m/s')
        self.points=np.array(waypoints if waypoints is not None else [[3.,.6],[3.,2.8],[6.8,2.8],[6.8,.6]])
        self.distance_m=0.;self.previous_position=None
        from collections import deque
        self.progress_history=deque(maxlen=101);self.stalled=False;self.mission_complete=False
        self.q0=np.array([.1,-.1,.1,-.1,.8,.8,1,1,-1.5,-1.5,-1.5,-1.5])
        self.last=np.zeros(12,np.float32);self.target=self.q0.copy();self.command=np.zeros(3)
        expected=[f'{leg}_{joint}_joint' for joint in ['hip','thigh','calf'] for leg in ['FL','FR','RL','RR']]
        assert robot.dof_names==expected
        robot.set_joint_positions(self.q0);robot.set_joint_velocities(np.zeros(12))
        robot.get_articulation_controller().set_gains(np.zeros(12),np.zeros(12))
        torch.set_num_threads(1)  # Small single-observation MLP; avoid thread-pool overhead.
        self.backend=backend
        if backend=='onnx':
            import sys
            sys.path.insert(0,'/factory/.runtime_deps/onnx')
            import onnxruntime as ort
            options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
            self.policy=ort.InferenceSession('/factory/models/go2/exported/policy.onnx',sess_options=options,providers=['CPUExecutionProvider'])
        else:self.policy=torch.jit.load('/factory/models/go2/exported/policy.pt',map_location='cpu').eval()
        emit('go2_policy_loaded',policy='official Isaac Lab flat Go2',localization='LiDAR/RF2O/AMCL' if localization else 'sensor estimator attachment pending before first control step' if localization_pending else 'simulator pose',waypoints=self.points.tolist(),
             cruise_command_m_s=self.cruise_speed,required_measured_cruise_m_s=None if motion_profile else 1.3,
             motion_profile=motion_profile,
             speed_scope='straight cruise; deliberate slowing at corners',policy_dt_s=.02,inference_backend=backend)

    def update(self,hold=False):
        hold=hold or self.stalled
        pos,quat=self.robot.get_world_pose();rot=Rotation.from_quat(quat[[1,2,3,0]])
        if self.previous_position is not None:self.distance_m+=float(np.linalg.norm(pos[:2]-self.previous_position))
        self.previous_position=pos[:2].copy()
        if self.fallen:return
        if pos[2]<.15 or rot.inv().apply([0,0,-1])[2]>-.3:
            self.fallen=True;self.emit('patrol_failed',reason='physical fall',position=pos.tolist());return
        if self.tick%4==0:
            if (self.motion_profile and self.motion_profile.get('stop_after_loop')
                    and self.waypoint>=len(self.points)):
                hold=True
                if not self.mission_complete:
                    self.mission_complete=True
                    self.emit('patrol_mission_completed',waypoints=self.waypoint,
                              behavior='one assigned circuit complete; zero velocity request, RL balance and camera monitoring remain active')
            navigation_xy=pos[:2] if self.localization is None else self.localization.pose()[:2]
            navigation_yaw=rot.as_euler('xyz')[2] if self.localization is None else self.localization.pose()[2]
            localized=self.localization is None or self.localization.valid()
            error=self.points[self.waypoint%len(self.points)]-navigation_xy
            passed=False
            if self.motion_profile and self.motion_profile.get('lookahead_m'):
                index=self.waypoint%len(self.points)
                previous=self.points[index-1] if self.waypoint else np.asarray(self.motion_profile['initial_position'][:2])
                segment=self.points[index]-previous
                length=float(np.linalg.norm(segment))
                along=float(np.dot(navigation_xy-previous,segment)/max(length,1e-9))
                cross=float(np.linalg.norm(navigation_xy-previous-segment*along/max(length,1e-9)))
                # Lookahead rounds corners, so a passed endpoint need not enter
                # the small circular arrival gate. Use the same estimated pose
                # to advance past its perpendicular plane within the corridor.
                passed=along>=length and cross<float(self.motion_profile.get('waypoint_corridor_m',1.25))
            if localized and (np.linalg.norm(error)<(.60 if self.motion_profile else .25) or (passed and self.route_planner is None)):
                self.emit('patrol_waypoint_reached',index=self.waypoint,position=pos.tolist(),
                          arrival='endpoint_plane' if passed else 'radius');self.waypoint+=1
                error=self.points[self.waypoint%len(self.points)]-navigation_xy
            turn=(np.arctan2(error[1],error[0])-navigation_yaw+np.pi)%(2*np.pi)-np.pi
            lookahead=self.motion_profile.get('lookahead_m') if self.motion_profile else None
            if lookahead:
                # Follow a point along the surveyed polyline rather than jumping
                # directly to the next corner. Only sensor-estimated XY is used.
                index=self.waypoint%len(self.points)
                previous=self.points[index-1] if self.waypoint else np.asarray(self.motion_profile['initial_position'][:2])
                end=self.points[index];segment=end-previous
                fraction=np.clip(np.dot(navigation_xy-previous,segment)/max(np.dot(segment,segment),1e-9),0.,1.)
                cursor=previous+fraction*segment;remaining=float(lookahead)
                for offset in range(len(self.points)):
                    end=self.points[(index+offset)%len(self.points)];length=float(np.linalg.norm(end-cursor))
                    if length>=remaining:
                        cursor=cursor+(end-cursor)*remaining/max(length,1e-9);break
                    remaining-=length;cursor=end.copy()
                error=cursor-navigation_xy
                turn=(np.arctan2(error[1],error[0])-navigation_yaw+np.pi)%(2*np.pi)-np.pi
            planner_blocked=False
            if self.route_planner is not None and localized:
                target,blocked=self.route_planner.target(navigation_xy,self.points[self.waypoint%len(self.points)],self.localization.now)
                planner_blocked=blocked
                hold=hold or blocked
                error=np.asarray(target)-navigation_xy
                turn=(np.arctan2(error[1],error[0])-navigation_yaw+np.pi)%(2*np.pi)-np.pi
            # The navigation layer supplies a velocity, never joint trajectories.
            # Turn in place when misaligned and brake for a physical corner.
            distance=float(np.linalg.norm(error))
            speed=min(self.cruise_speed,np.sqrt(2*1.5*max(0.,distance-.15)))
            self.command=np.array([speed if abs(turn)<.35 else 0.,0,np.clip(2.8*turn,-1.5,1.5)])
            # Fleet right-of-way affects velocity requests, never RL joint actions.
            if hold:self.command=np.zeros(3)
            if self.motion_profile:
                # Smooth only navigation requests. The learned joint policy,
                # observation contract, action scale and PD gains are unchanged.
                profile=self.motion_profile
                desired=np.array([min(self.cruise_speed,np.sqrt(2*.3*max(0.,distance-.25)))*max(0.,np.cos(turn))**2,
                                  0.,np.clip(1.5*turn,-profile['yaw_rate_rad_s'],profile['yaw_rate_rad_s'])])
                if lookahead:
                    desired[0]=self.cruise_speed*max(.2,np.cos(turn))
                    desired[2]=np.clip(2*desired[0]*np.sin(turn)/max(distance,.2),-profile['yaw_rate_rad_s'],profile['yaw_rate_rad_s'])
                    if profile.get('heading_brake',False):
                        # Brake translation before a large heading correction.
                        # Keep yaw authority when forward speed falls; the same
                        # learned velocity-conditioned policy still makes steps.
                        desired[0]=self.cruise_speed*max(0.,np.cos(turn))**2
                        desired[2]=np.clip(1.8*turn,-profile['yaw_rate_rad_s'],profile['yaw_rate_rad_s'])
                if abs(turn)>1.3:
                    desired[0]=0.
                    # Pure-pursuit curvature tends to zero for a target behind
                    # the robot (sin(pi)==0), leaving the old follower stalled.
                    # Recover heading with the same RL velocity interface.
                    desired[2]=np.clip(1.5*turn,-profile['yaw_rate_rad_s'],profile['yaw_rate_rad_s'])
                if hold:desired[:]=0.
                previous=getattr(self,'smooth_command',np.zeros(3))
                limits=np.array([profile['acceleration_m_s2'],.3,profile['yaw_acceleration_rad_s2']])*.02
                self.command=previous+np.clip(desired-previous,-limits,limits)
                self.smooth_command=self.command.copy()
            if not localized or planner_blocked:
                self.command[:]=0.
                if self.motion_profile:self.smooth_command[:]=0.
            obs=np.concatenate([rot.inv().apply(self.robot.get_linear_velocity()),rot.inv().apply(self.robot.get_angular_velocity()),
                rot.inv().apply([0,0,-1]),self.command,self.robot.get_joint_positions()-self.q0,self.robot.get_joint_velocities(),self.last]).astype(np.float32)
            started=time.perf_counter()
            if self.backend=='onnx':self.last=self.policy.run(None,{'obs':obs[None]})[0][0]
            else:
                with torch.inference_mode():self.last=self.policy(torch.from_numpy(obs)[None]).numpy()[0]
            self.inference_ms=(time.perf_counter()-started)*1000
            self.target=self.q0+.25*self.last
        q=self.robot.get_joint_positions();qd=self.robot.get_joint_velocities()
        torque=np.clip(25*(self.target-q)-.5*qd,np.clip(23.7*(-1-qd/30.1),-23.7,0),np.clip(23.7*(1-qd/30.1),0,23.7))
        self.robot.apply_action(ArticulationAction(joint_efforts=torque))
        if self.tick%20==0:
            self.progress_history.append((navigation_xy.copy(),float(self.command[0]),float(navigation_yaw),float(self.command[2])))
            if (len(self.progress_history)==101 and not self.stalled and not hold
                    and np.linalg.norm(navigation_xy-self.progress_history[0][0])<.2
                    and sum(row[1]>.5 for row in self.progress_history)>80):
                self.stalled=True;self.emit('patrol_progress_stall',position=pos.tolist(),waypoint=self.waypoint,window_sim_s=10.)
            if len(self.progress_history)==101 and not self.stalled and not hold:
                yaw_change=abs((navigation_yaw-self.progress_history[0][2]+np.pi)%(2*np.pi)-np.pi)
                if yaw_change<.08 and np.linalg.norm(navigation_xy-self.progress_history[0][0])<.15 and sum(abs(row[3])>.3 for row in self.progress_history)>80:
                    self.stalled=True
                    self.emit('patrol_progress_stall',reason='turn requested without observed yaw progress',
                              window_sim_s=10.,navigation_source='sensor estimate' if self.localization else 'simulator',position=pos.tolist())
            self.emit('go2_rl_control',position=pos.tolist(),command=self.command.tolist(),policy_output=self.last.tolist(),torque=torque.tolist(),waypoint=self.waypoint,inference_ms=self.inference_ms,inference_device='CPU',
             controller_time_s=self.tick*.005,measured_world_velocity_m_s=self.robot.get_linear_velocity().tolist(),
             measured_angular_velocity_rad_s=self.robot.get_angular_velocity().tolist(),orientation_wxyz=quat.tolist(),
             measured_forward_velocity_m_s=float(rot.inv().apply(self.robot.get_linear_velocity())[0]))
        self.tick+=1
