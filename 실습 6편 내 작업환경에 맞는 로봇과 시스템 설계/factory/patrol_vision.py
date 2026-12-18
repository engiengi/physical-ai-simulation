"""RGB person detection plus an objective floor-zone crossing, independent of jobs."""
import base64,io,json,urllib.request,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from pxr import UsdGeom,Gf
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.sensors.camera import Camera
from factory.evidence import save_rgb


class PatrolVision:
    def __init__(self,robot,tasks,emit,out,profile=None):
        self.robot=robot;self.tasks=tasks;self.emit=emit;self.out=Path(out);self.alerted=False;self.detected=0
        self.profile=profile or {};self.inside_count=0;self.localization=None
        self.zone_min=np.array(self.profile.get('zone_min_xy',[4.,2.3]))
        self.zone_max=np.array(self.profile.get('zone_max_xy',[5.,3.3]))
        self.actor_start=np.array(self.profile.get('actor_start',[4.5,3.6,0.]))
        self.actor_end=np.array(self.profile.get('actor_end',[4.5,2.8,0.]))
        actor=add_reference_to_stage('https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/People/Characters/F_Business_02/F_Business_02.usd','/World/PatrolPerson')
        xf=UsdGeom.Xformable(actor);xf.ClearXformOpOrder();self.actor_move=xf.AddTranslateOp();self.actor_move.Set(Gf.Vec3d(*self.actor_start))
        if self.profile.get('actor_pose')=='standing':
            from factory.scenario_person import standing_pose
            emit('patrol_actor_presentation',**standing_pose(actor))
        if profile:
            from factory.layout_assets import Assets
            art=Assets(actor.GetStage());yellow=art.material('RemoteRestrictedYellow',(.92,.58,.03))
            center=(self.zone_min+self.zone_max)/2;size=self.zone_max-self.zone_min
            for axis in [0,1]:
                for sign in [-1,1]:
                    pos=[*center,.006];pos[axis]+=sign*size[axis]/2
                    dims=[*size,.008];dims[axis]=.035
                    art.box(f'/World/RemoteRestricted/Boundary_{axis}_{sign}'.replace('-','m'),pos,dims,yellow)
            art.label('/World/Signs/RemoteRestricted','RESTRICTED / AUTHORIZED STAFF ONLY',[center[0],self.zone_min[1]-.18,.012],1.8,.25,floor=True)
        from factory.patrol_environment import install_patrol_thresholds
        self.thresholds = install_patrol_thresholds(actor.GetStage(), self.profile)
        self.threshold_state = {}
        if self.thresholds:
            emit('patrol_threshold_configuration', thresholds=self.thresholds,
                 scope='physical low factory cable protectors; not stairs or rough-terrain certification')
        emit('patrol_vision_condition',zone_min_xy=self.zone_min.tolist(),zone_max_xy=self.zone_max.tolist(),profile=self.profile,
             detector_input='RGB only; scenario actor pose used exclusively for evaluation')
        self.camera=Camera('/World/PatrolRobotCamera',resolution=(512,512))
        self.record=Camera('/World/PatrolRecord',resolution=(960,540))

    def initialize(self):
        for camera in [self.camera,self.record]:camera.initialize();camera.set_clipping_range(.01,100.)
        self.camera.set_focal_length(1.8);self.camera.set_horizontal_aperture(3.6)
        self.record.set_focal_length(2.4);self.record.set_horizontal_aperture(3.6)
        set_camera_view(np.array([8.,-1.,4.]),np.array([4.5,1.8,.3]),camera_prim_path=self.record.prim_path)

    def pose(self,t):
        pos,quat=self.robot.get_world_pose();rot=Rotation.from_quat(quat[[1,2,3,0]])
        for i, threshold in enumerate(self.thresholds):
            x, y = threshold['center_xy']
            direction = threshold.get('travel_direction_y', 1)
            progress = float(direction*(pos[1]-y))
            if abs(pos[0]-x) < threshold['width_m']/2-.15:
                if i not in self.threshold_state and -.9 < progress < -.5:
                    self.threshold_state[i] = 'approaching'
                    self.emit('patrol_threshold_approach', threshold=i, position=pos.tolist(),
                              simulation_time_s=t, used_for_control=False)
                if self.threshold_state.get(i) == 'approaching' and progress > .6:
                    self.threshold_state[i] = 'crossed'
                    self.emit('patrol_threshold_crossed', threshold=i, position=pos.tolist(),
                              simulation_time_s=t, used_for_control=False,
                              scope='body traversed the obstacle footprint; inspect physical trajectory for fall/contact quality')
        offset=np.array([-3.4*np.tanh(pos[0]/3.),-3. if pos[1]>-7 else 3.,3.1])
        set_camera_view(pos+offset,pos+np.array([0.,0.,.2]),camera_prim_path=self.record.prim_path)
        self.eye=pos+rot.apply([.2,0,.25]);look=self.eye+rot.apply([3,0,.35])
        set_camera_view(self.eye,look,camera_prim_path=self.camera.prim_path)
        # Explicit scenario actor animation; detection does not receive its pose.
        progress=np.clip((t-self.profile.get('actor_entry_start_s',5))/self.profile.get('actor_entry_duration_s',5),0,1)
        self.actor_position=(self.actor_start+progress*(self.actor_end-self.actor_start)).tolist()
        self.actor_move.Set(Gf.Vec3d(*self.actor_position))

    def inspect(self,step):
        try:
            rgb=self.camera.get_rgba()[...,:3].astype(np.uint8);buf=io.BytesIO();Image.fromarray(rgb).save(buf,format='PNG',compress_level=1)
            image=self.out/'perception_inputs'/f'person_{step:06d}.png'
            image.parent.mkdir(parents=True,exist_ok=True);image.write_bytes(buf.getvalue())
            request=urllib.request.Request('http://127.0.0.1:18766',json.dumps({'image':base64.b64encode(buf.getvalue()).decode()}).encode(),{'Content-Type':'application/json'})
            with urllib.request.urlopen(request,timeout=15) as response:detection=json.load(response)
            self.emit('patrol_camera_detection',step=step,image=str(image),
                      sha256=hashlib.sha256(buf.getvalue()).hexdigest(),**detection)
            # Evaluation only: never sent to the detector or used by the zone gate.
            self.emit('patrol_actor_reference',step=step,position=self.actor_position,
                      root_inside_zone=bool(np.all(np.array(self.actor_position[:2])>=self.zone_min) and np.all(np.array(self.actor_position[:2])<=self.zone_max)),
                      scope='scenario actor root proxy; not a full-body contact measurement',used_for_detection=False)
            self.detected+=len(detection['persons'])
            inside_this_frame=False
            for person in detection['persons']:
                box=person['box'];pixel=np.array([[(box[0]+box[2])/2,box[3]]])
                if self.localization:
                    if not self.localization.valid():
                        self.emit('patrol_zone_unavailable',reason='localization stale');continue
                    pose=self.localization.pose()
                    # Fixed camera extrinsics and floor/body-height calibration.
                    # Navigation position/yaw come only from the LiDAR estimate.
                    rotation=Rotation.from_euler('z',pose[2])
                    eye=np.r_[pose[:2],.32]+rotation.apply([.2,0,.25])
                    k=self.camera.get_intrinsics_matrix();u,v=pixel[0]
                    body_ray=np.array([1.,-(u-k[0,2])/k[0,0],-(v-k[1,2])/k[1,1]])
                    body_ray=Rotation.from_euler('y',-np.arctan2(.35,3.)).apply(body_ray)
                    ray=rotation.apply(body_ray)
                else:
                    eye=self.eye
                    ray=self.camera.get_world_points_from_image_coords(pixel,np.array([1.]))[0]-eye
                if ray[2]>=-.01:continue
                foot=eye+ray*(-eye[2]/ray[2]);inset=self.profile.get('zone_inset_m',0.)
                inside=bool(np.all(foot[:2]>=self.zone_min+inset) and np.all(foot[:2]<=self.zone_max-inset))
                inside_this_frame|=inside
                self.emit('patrol_zone_observation',inside=bool(inside),foot_world=foot.tolist(),score=person['score'])
                if inside and self.inside_count+1>=self.profile.get('zone_confirmation_frames',1) and not self.alerted:
                    shot=self.out/'alerts'/f'person_{step:06d}.png';save_rgb(self.camera,shot)
                    self.tasks.patrol_alert('restricted_zone','camera_person_0',foot.tolist(),str(shot),'RGB feet ray / calibrated floor plane + RTX scan-map pose' if self.localization else 'RGB feet ray / floor plane + simulator robot pose')
                    alerts=[{'type':'restricted_zone_entry','screenshot':str(shot),'position':foot.tolist(),'confidence':person['score']}]
                    (self.out/'alerts.json').write_text(json.dumps(alerts,indent=2));self.alerted=True
            self.inside_count=self.inside_count+1 if inside_this_frame else 0
        except Exception as exc:self.emit('patrol_perception_failed',error=repr(exc),production_unaffected=True)

    def capture_placement(self,world):
        """A real final overview and endpoint clearance rays, for media review."""
        import omni.physx
        centre=np.array(self.actor_end)
        camera=Camera('/World/ActorPlacementRecord',resolution=(1280,720))
        camera.initialize();camera.set_focal_length(2.4);camera.set_horizontal_aperture(3.6)
        camera.set_clipping_range(.01,100.)
        set_camera_view(centre+np.array([-3.,-4.,3.2]),centre+np.array([0.,0.,1.]),
                        camera_prim_path=camera.prim_path)
        for _ in range(12):world.render()
        save_rgb(camera,self.out/'person_placement.png')
        rays=[]
        query=omni.physx.get_physx_scene_query_interface()
        for endpoint in [self.actor_start,self.actor_end]:
            for z in [.3,1.,1.6]:
                origin=[float(endpoint[0]),float(endpoint[1]),z]
                for direction in [[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.],[0.,-1.,0.]]:
                    hit=query.raycast_closest(origin,direction,10.)
                    rays.append({'origin':origin,'direction':direction,'hit':bool(hit['hit']),
                                 'distance_m':float(hit['distance']) if hit['hit'] else None,
                                 'collision':str(hit.get('collision',''))})
        (self.out/'person_placement_review.json').write_text(json.dumps({
            'actor_start':self.actor_start.tolist(),'actor_end':self.actor_end.tolist(),
            'rays':rays,'image':'person_placement.png',
            'scope':'rendered final pose and horizontal endpoint clearance; not full-body collision certification',
            'used_for_detection_or_control':False},indent=2))
