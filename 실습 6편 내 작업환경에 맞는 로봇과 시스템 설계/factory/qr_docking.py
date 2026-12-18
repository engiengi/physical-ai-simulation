"""Camera QR docking prototype: rendered RGB -> corners -> PnP -> wheel request.

The chassis pose is used only to mount a physical sensor in the simulator.
Control consumes the rendered image, camera calibration and surveyed marker-to-
dock transform. It never receives simulator chassis position as an estimate.
This is conventional visual servoing, not a learned policy or validated safety system.
"""
import hashlib,json,math
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

MARKER_TEXT='PHYSICAL_AI_FACTORY_LOADING_DOCK_01'
CAMERA_LOCAL=np.array([-.88,-.10,.50])
BODY_FROM_CAMERA=np.array([[0.,0.,-1.],[1.,0.,0.],[0.,-1.,0.]])
MARKER_CENTER=np.array([2.65,-2.80,.58])
DOCK_ORIGIN=np.array([4.166072,-2.542649,.08])
CODE_SIZE=.40


def install_marker(stage):
    from factory.layout_assets import Assets
    folder=Path('/factory/assets/docking');folder.mkdir(parents=True,exist_ok=True)
    # QR encoding is deterministic printed signage, not a generated sensor image.
    encoder=cv2.QRCodeEncoder_create();code=encoder.encode(MARKER_TEXT)
    # OpenCV includes a two-module quiet border; find the actual symbol bounds.
    yy,xx=np.where(code<128);left,right=xx.min(),xx.max()+1;top,bottom=yy.min(),yy.max()+1
    symbol=code[top:bottom,left:right]
    border=4;printed=np.pad(symbol,border,constant_values=255)
    printed=cv2.resize(printed,None,fx=16,fy=16,interpolation=cv2.INTER_NEAREST)
    texture=folder/'loading_dock_qr.png';cv2.imwrite(str(texture),printed)
    width=CODE_SIZE*(symbol.shape[0]+2*border)/symbol.shape[0]
    art=Assets(stage);material=art.material('DockQR',(1,1,1),roughness=1.,texture=str(texture))
    x,y,z=MARKER_CENTER
    art.panel('/World/LoadingDockQR/Print',[(x,y-width/2,z-width/2),(x,y+width/2,z-width/2),
        (x,y+width/2,z+width/2),(x,y-width/2,z+width/2)],material)
    steel=art.material('DockQRFrame',(.18,.20,.22),roughness=.8)
    art.box('/World/LoadingDockQR/Backing',[x-.008,y,z],[.015,width+.025,width+.025],steel,True)
    art.box('/World/LoadingDockQR/Post',[x-.02,y,z/2],[.035,.035,z],steel,True)
    return {'payload':MARKER_TEXT,'symbol_size_m':CODE_SIZE,'printed_board_width_m':width,
            'marker_center_world':MARKER_CENTER.tolist(),'surveyed_dock_origin_world':DOCK_ORIGIN.tolist(),
            'camera_mount_body':CAMERA_LOCAL.tolist(),'camera_to_body_rotation':BODY_FROM_CAMERA.tolist(),
            'texture_sha256':hashlib.sha256(texture.read_bytes()).hexdigest(),
            'control_source':'rendered QR image/PnP, not ground-truth chassis pose',
            'status':'implementation awaiting physical closed-loop evaluation'}


class QRDock:
    def __init__(self,robot,emit,out,motion_profile='baseline',vision_profile='baseline',speed_scale=1.):
        from isaacsim.sensors.camera import Camera
        if motion_profile not in ('baseline','responsive','efficient'):raise ValueError('Unknown docking motion profile')
        if not .25<=speed_scale<=1.:raise ValueError('Dock speed scale must be .25..1')
        self.speed_scale=float(speed_scale)
        self.motion_profile=motion_profile
        if vision_profile not in ('baseline','multiscale'):raise ValueError('Unknown QR vision profile')
        self.vision_profile=vision_profile;self.previous_corners=None
        self.previous_command=np.zeros(2);self.previous_command_time=None
        self.robot=robot;self.emit=emit;self.out=Path(out)/'qr_docking';self.out.mkdir(parents=True,exist_ok=True)
        self.camera=Camera('/World/AMRDockingCamera',resolution=(3840,2160))
        self.detector=cv2.QRCodeDetector();self.frame=0;self.last_capture=-1.;self.last_observation=None
        self.stable=0;self.finished=False
        self.observations=deque(maxlen=3);self.direction=-1.;self.stage='align_approach';self.approach_distance=1.2 if motion_profile=='efficient' else 1.6
        self.points=np.array([[-.5,-.5,0],[.5,-.5,0],[.5,.5,0],[-.5,.5,0]],np.float64)*CODE_SIZE
        # Marker axes at the nominal dock are camera-like: +x left-body, +y down,
        # +z rearward. This is surveyed installation geometry, not online truth.
        self.goal_in_marker=BODY_FROM_CAMERA.T@(DOCK_ORIGIN-MARKER_CENTER)

    def initialize(self):
        self.camera.initialize();self.camera.set_focal_length(1.8);self.camera.set_horizontal_aperture(3.6)
        self.camera.set_clipping_range(.08,5.)
        self.mount()
        self.emit('qr_dock_configuration',camera=self.camera.prim_path,code_size_m=CODE_SIZE,
            goal_origin_in_marker_m=self.goal_in_marker.tolist(),ground_truth_control=False,
            policy='conventional image-based relative-pose docking',accepted_payload=MARKER_TEXT,
            motion_profile=self.motion_profile,vision_profile=self.vision_profile)

    def mount(self):
        p,q=self.robot.get_world_pose();rotation=Rotation.from_quat(q[[1,2,3,0]])
        camera_rotation=rotation*Rotation.from_matrix(BODY_FROM_CAMERA)
        self.camera.set_world_pose(p+rotation.apply(CAMERA_LOCAL),camera_rotation.as_quat()[[3,0,1,2]],camera_axes='ros')

    def observe(self,sim_time):
        frame=self.camera.get_current_frame();stamp=float(frame.get('rendering_time',-1.))
        if stamp<=self.last_capture:return None
        self.last_capture=stamp
        rgb=np.asarray(self.camera.get_rgba())[...,:3].astype(np.uint8)
        if self.vision_profile=='multiscale':
            from factory.qr_detection import decode
            text,corners,method=decode(rgb,self.detector,self.previous_corners)
        else:
            detection_rgb=cv2.resize(rgb,(rgb.shape[1]//2,rgb.shape[0]//2),interpolation=cv2.INTER_AREA)
            text,corners,_=self.detector.detectAndDecode(detection_rgb)
            if corners is not None:corners=corners*2.0
            method='half_resolution'
        result={'simulation_time_s':sim_time,'image_time_s':stamp,'detected':False,'frame':self.frame,'decode_method':method}
        if text==MARKER_TEXT and corners is not None:
            self.previous_corners=corners.copy()
            K=np.asarray(self.camera.get_intrinsics_matrix(),dtype=np.float64)
            image_points=corners.reshape(4,2).astype(np.float64)
            # Refine the actually detected printed corners, without using a
            # simulator pose. Quantized corners make planar yaw noisy at range.
            refined=image_points.astype(np.float32).reshape(4,1,2)
            cv2.cornerSubPix(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),refined,(5,5),(-1,-1),
                (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,40,.001))
            image_points=refined.reshape(4,2).astype(np.float64)
            ok,rvec,tvec=cv2.solvePnP(self.points,image_points,K,None,flags=cv2.SOLVEPNP_ITERATIVE)
            if ok and tvec[2,0]>.08:
                # This loading dock has a surveyed vertical marker at the rear
                # camera's height and a flat floor. Fit its three planar DOFs
                # instead of noisy unconstrained six-DOF pose. No online robot
                # truth is consumed; nonplanar floors require another model.
                initial=[float(rvec[1,0]),float(tvec[0,0]),float(tvec[2,0])]
                def residual(v):
                    return (cv2.projectPoints(self.points,np.array([0.,v[0],0.]),
                        np.array([v[1],0.,v[2]]),K,None)[0].reshape(4,2)-image_points).ravel()
                fit=least_squares(residual,initial,loss='soft_l1',f_scale=1.,max_nfev=30)
                rvec=np.array([[0.],[fit.x[0]],[0.]])
                tvec=np.array([[fit.x[1]],[0.],[fit.x[2]]])
                R=cv2.Rodrigues(rvec)[0];projection=cv2.projectPoints(self.points,rvec,tvec,K,None)[0].reshape(4,2)
                error=float(np.sqrt(np.mean(np.sum((projection-image_points)**2,axis=1))))
                target=CAMERA_LOCAL+BODY_FROM_CAMERA@(tvec[:,0]+R@self.goal_in_marker)
                target_R=BODY_FROM_CAMERA@R@BODY_FROM_CAMERA.T
                yaw=math.atan2(target_R[1,0],target_R[0,0])
                result.update(detected=error<2.,payload=text,corners_px=image_points.tolist(),intrinsics=K.tolist(),
                    marker_translation_camera_m=tvec[:,0].tolist(),marker_rodrigues=rvec[:,0].tolist(),
                    reprojection_rms_px=error,target_error_body_m=target.tolist(),target_yaw_error_rad=yaw)
                if result['detected']:
                    self.observations.append((stamp,*target[:2],yaw))
                    self.last_observation=result
        if self.frame%5==0 or result['detected'] and self.frame<5:
            path=self.out/f'rgb_{self.frame:06d}.png';cv2.imwrite(str(path),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            result['image']=str(path);result['image_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        self.emit('qr_dock_observation',**result);self.frame+=1
        return result

    def command(self,sim_time):
        command,state=self.raw_command(sim_time)
        command=command*self.speed_scale
        # Emergency/stale stops are immediate. Smooth only ordinary tracking
        # requests, retaining all close-range and arrival tolerances.
        moving_states=('forward_approach_alignment','straight_final_approach','visual_approach','align_heading','final_alignment')
        if self.motion_profile in ('responsive','efficient') and state in moving_states:
            heading_stop=bool(command[0]==0.)
            dt=.05 if self.previous_command_time is None else max(0.,min(.05,sim_time-self.previous_command_time))
            step=np.array([.30,1.0])*dt
            command=self.previous_command+np.clip(command-self.previous_command,-step,step)
            if heading_stop:command[0]=0.
        self.previous_command=command.copy();self.previous_command_time=sim_time
        return command,state

    def raw_command(self,sim_time):
        observation=self.last_observation
        if observation is None or sim_time-observation['image_time_s']>.25:
            self.stable=0;return np.zeros(2),'marker_missing_or_stale'
        recent=[r for r in self.observations if sim_time-r[0]<.2]
        if not recent:return np.zeros(2),'filtered_observation_stale'
        x,y,yaw=np.median(np.asarray(recent)[:,1:],axis=0)
        if self.stage=='align_approach':
            # Use a shallow-angle forward approach in the surveyed dock axes.
            # A polar point turn near the staging point can lose a fixed camera's
            # marker when Nav2 arrives with a lateral offset.
            longitudinal=math.cos(yaw)*x+math.sin(yaw)*y+self.approach_distance
            lateral=math.cos(yaw)*y-math.sin(yaw)*x
            efficient=self.motion_profile=='efficient'
            extra=.2 if efficient else .4
            if longitudinal<.10 and abs(lateral)>.03 and self.approach_distance<(1.59 if efficient else 2.39):
                self.approach_distance+=extra;longitudinal+=extra
                self.emit('qr_alignment_runway_extended',simulation_time_s=sim_time,
                    approach_distance_m=self.approach_distance,source='QR lateral error')
            if abs(longitudinal)<.08 and abs(lateral)<.03:
                self.stage='align_heading';self.stable=0
            else:
                desired=math.atan2(lateral,max(longitudinal,.35))
                desired=float(np.clip(desired,-.55 if efficient else -.25,.55 if efficient else .25))
                vmax=.18 if efficient else .14 if self.motion_profile=='responsive' else .08
                v=float(np.clip(.35*longitudinal,-.025,vmax))
                turn_limit=.22 if efficient else .10
                return np.array([v,np.clip(1.5*(yaw+desired),-turn_limit,turn_limit)]),'forward_approach_alignment'
        if self.stage=='align_heading':
            # Latch the orientation phase: a noisy planar pose near the staging
            # point must not repeatedly switch back to a polar bearing turn.
            if abs(yaw)<math.radians(2.):self.stable+=1
            else:self.stable=0
            if self.stable>=10:
                self.stage='final_approach';self.direction=-1.;self.stable=0
                self.emit('qr_approach_alignment_complete',simulation_time_s=sim_time,
                    source='QR measured relative pose',ground_truth_control=False)
                return np.zeros(2),'approach_aligned'
            return np.array([0.,np.clip(1.2*yaw,-.10,.10)]),'align_heading'
        rho=math.hypot(x,y)
        if self.stage=='final_approach' and rho<.008 and abs(yaw)<math.radians(.8):
            self.stable+=1;self.finished=self.stable>=10
            return np.zeros(2),'settling' if not self.finished else 'docked'
        self.stable=0
        if self.stage=='final_approach' and rho>.03:
            # Track the surveyed straight dock axis. Correct heading before
            # entering the tight fixture envelope; preserve QR freshness stop.
            vmax=(.14 if self.motion_profile=='efficient' else .10) if self.motion_profile in ('responsive','efficient') and rho>.30 else .06
            v=np.clip(.35*x,-vmax,.03) if abs(yaw)<math.radians(8.) else 0.
            lateral=math.cos(yaw)*y-math.sin(yaw)*x
            return np.array([v,np.clip(1.5*yaw-4.*lateral,-.12,.12)]),'straight_final_approach'
        # The polar bearing becomes undefined at the target. Small pixel noise
        # must not command a large turn and move the marker out of view.
        # Inside the final 3 cm, align first and make a slow longitudinal trim.
        if rho<.03:
            v=0. if abs(yaw)>math.radians(1.5) else np.clip(.3*x,-.012,.012)
            return np.array([v,np.clip(1.2*yaw,-.10,.10)]),'final_alignment'
        # Permit a physical forward correction after overshoot. The previous
        # reverse-only law spun in place once the target was ahead of the body.
        # Hysteresis avoids changing direction on each noisy QR observation.
        if x>.015:self.direction=1.
        elif x<-.015:self.direction=-1.
        alpha=(math.atan2(self.direction*y,self.direction*x)+math.pi)%(2*math.pi)-math.pi
        beta=(yaw-alpha+math.pi)%(2*math.pi)-math.pi
        v=self.direction*min(.06,.35*rho)
        omega=float(np.clip(1.5*alpha-.5*beta,-.12,.12))
        if abs(alpha)>.7:v=0.
        return np.array([v,omega]),'visual_approach'
