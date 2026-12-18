"""Calibrated fixed RGB-D station tracker for one scheduled industrial carton.

Uses RGB carton appearance and rendered depth, never semantic IDs, object USD
transforms, or simulator velocities. Product identity is the active work order;
multiple plausible components are rejected rather than silently associated.
"""
from collections import deque
from pathlib import Path
import numpy as np
from scipy.ndimage import label,find_objects
from scipy.spatial.transform import Rotation
from PIL import Image
from isaacsim.sensors.camera import Camera
from isaacsim.core.utils.viewports import set_camera_view
from factory.rgbd_geometry import fit_carton_top,fit_bin_carton_face,close_mask


class CartonRGBD:
    def __init__(self,emit,output,belt_height=.7753,optimized=False,name='ConveyorRGBD',eye=None,target=None,resolution=(1280,384),roi_xy=(-3.95,3.6,-2.4,-1.6),strict_time=True):
        self.save_images=True
        self.optimized=optimized;self.strict_time=strict_time
        self.emit=emit;self.output=Path(output);self.height=belt_height
        self.roi_xy=roi_xy
        self.camera=Camera('/World/'+name,resolution=resolution)
        self.camera.initialize();self.camera.set_clipping_range(.05,15.)
        self.camera.set_focal_length(2.4);self.camera.set_horizontal_aperture(3.8)
        # Oblique calibrated mount clears the inspection gantry crossbar.
        eye=np.array([2.,-3.,7.] if eye is None else eye);forward=np.array([-.15,-2.,.8] if target is None else target)-eye
        forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0,1,0]);right/=np.linalg.norm(right)
        up=np.cross(right,forward)
        orientation=Rotation.from_matrix(np.column_stack([right,up,-forward])).as_quat()[[3,0,1,2]]
        self.camera.set_world_pose(eye,orientation,camera_axes='usd')
        self.eye=eye;self.rotation=np.column_stack([right,up,-forward]);self.intrinsics=self.camera.get_intrinsics_matrix()
        self.camera.add_distance_to_image_plane_to_frame()
        self.history=deque(maxlen=6);self.observation=None;self.last=-1.;self.sequence=0
        emit('carton_rgbd_configuration',input='actual RGB + distance_to_image_plane',
             identity='one active work order in conveyor ROI; not a semantic-ID camera',
             dimensions_m=[.2,.2,.2],pose_source='fixed camera calibration and depth only',
             update_period_s=.1,roi_world=[[roi_xy[0],roi_xy[2],belt_height+.11],[roi_xy[1],roi_xy[3],belt_height+.29]],camera=name)

    def unproject(self,x,y,depth):
        if not self.optimized:return self.camera.get_world_points_from_image_coords(np.column_stack([x,y]),depth)
        k=self.intrinsics
        return np.c_[(x-k[0,2])*depth/k[0,0],-(y-k[1,2])*depth/k[1,1],-depth]@self.rotation.T+self.eye

    def fit_surface(self,cloud):
        return fit_carton_top(cloud)

    def update(self,now,object_id):
        if now-self.last<.099:return
        self.last=now;self.sequence+=1
        rgba=np.asarray(self.camera.get_rgba())
        if rgba.ndim!=3:self.observation=None;return
        rgb=rgba[...,:3].astype(np.uint8)
        depth=self.camera.get_depth()
        if depth is None:self.observation=None;return
        r,g,b=rgb.astype(float).transpose(2,0,1)
        mask=(r>g*1.025)&(g>b*1.055)&(r>65)&np.isfinite(depth)&(depth>.1)&(depth<10.)
        y,x=np.where(mask)
        if len(x):
            points=self.unproject(x,y,depth[y,x])
            valid=(points[:,0]>self.roi_xy[0])&(points[:,0]<self.roi_xy[1])&(points[:,1]>self.roi_xy[2])&(points[:,1]<self.roi_xy[3])&(points[:,2]>self.height+.11)&(points[:,2]<self.height+.29)
            mask[:]=False;mask[y[valid],x[valid]]=True
        # Packing tape divides the kraft pixels; close short gaps before fitting.
        # Missing/occluded whole cartons still produce no component.
        components,count=label(close_mask(mask,9));candidates=[]
        for index,region in enumerate(find_objects(components),start=1):
            if region is None:continue
            # Closing joins components only; depth from filled pixels may belong
            # to a rail or robot occluder and must not enter the carton fit.
            if self.optimized:
                yy,xx=np.where((components[region]==index)&mask[region]);yy+=region[0].start;xx+=region[1].start
            else:yy,xx=np.where((components==index)&mask)
            if len(xx)<60:continue
            cloud=self.unproject(xx,yy,depth[yy,xx])
            low,high=np.percentile(cloud,[2,98],axis=0);extent=high-low
            fitted=self.fit_surface(cloud)
            if fitted is not None and np.all(extent[:2]<.32):
                candidates.append((cloud,low,high,fitted))
        self.observation=None
        if len(candidates)==1:
            cloud,low,high,fitted=candidates[0]
            extra={}
            if isinstance(fitted,dict):
                centre,dimensions,top_points,angle=(fitted[k] for k in ['position','dimensions','top_points','yaw'])
                extra={k:v for k,v in fitted.items() if k not in ['position','dimensions','top_points','yaw']}
            else:
                centre,dimensions,top_points,angle=fitted
            if self.history and self.history[-1][2]!=object_id:self.history.clear()
            self.history.append((now,centre.copy(),object_id))
            velocity=np.zeros(3)
            if len(self.history)>2:
                times=np.array([p[0] for p in self.history]);positions=np.array([p[1] for p in self.history]);times-=times.mean()
                velocity=np.sum(times[:,None]*(positions-positions.mean(0)),axis=0)/np.sum(times**2)
            self.observation={'object_id':object_id,'position':centre.tolist(),'velocity':velocity.tolist(),
                              'simulation_time_s':now,'image_capture_time_s':float(self.camera.get_current_frame()['rendering_time']),'samples':len(self.history),'surface_points':len(cloud),
                              'extent_xy_m':(high-low)[:2].tolist(),'top_edge_lengths_m':dimensions.tolist(),
                              'top_surface_points':top_points,'top_yaw_rad':angle,'source':'calibrated RGB-D oriented carton top',**extra}
        if self.save_images and (self.sequence%10==1 or (self.observation is None and not self.optimized)):
            folder=self.output/'tracking_inputs';folder.mkdir(parents=True,exist_ok=True)
            Image.fromarray(rgb).save(folder/f'{self.sequence:06d}.png',compress_level=1)
            np.savez_compressed(folder/f'{self.sequence:06d}.npz',depth=depth,mask=mask,intrinsics=self.camera.get_intrinsics_matrix())
        self.emit('carton_rgbd_observation',camera=self.camera.prim_path,simulation_time_s=now,candidates=len(candidates),measurement=self.observation)

    def latest(self,now,object_id):
        o=self.observation
        if o is None or o['object_id']!=object_id or now-o['simulation_time_s']>.25:return None
        if self.strict_time and now-o['image_capture_time_s']>.35:return None
        return o


class CargoRGBD:
    """Oblique cargo camera clears the loading arm; fixed calibrated mount."""
    def __init__(self,tray,inner,emit,output,strict_time=True):
        self.save_images=True
        self.strict_time=strict_time
        self.tray=tray;self.inner=np.array(inner);self.emit=emit;self.output=Path(output)
        self.camera=Camera('/World/CargoRGBD',resolution=(384,384))
        self.camera.initialize();self.camera.set_focal_length(2.4);self.camera.set_horizontal_aperture(2.8)
        self.camera.set_clipping_range(.05,3.);self.camera.add_distance_to_image_plane_to_frame()
        self.eye=np.array([0.,-.55,.65]);forward=np.array([0.,0.,.12])-self.eye;forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,forward)
        self.optical_rotation=Rotation.from_matrix(np.column_stack([right,up,-forward]))
        self.measurement=None;self.history=deque(maxlen=6);self.sequence=0
        self.last=-1.;self.mount()
        emit('cargo_rgbd_configuration',camera_position_in_tray=self.eye.tolist(),
             camera_rotation_in_tray_xyzw=self.optical_rotation.as_quat().tolist(),
             inference='actual RGB/depth + fixed optical calibration; no object transform input')

    def mount(self):
        # Physical sensor mount only; inferred points stay in the local tray frame.
        p,q=self.tray.get_world_poses(usd=False);rotation=Rotation.from_quat(q[0][[1,2,3,0]])
        self.camera.set_world_pose(p[0]+rotation.apply(self.eye),(rotation*self.optical_rotation).as_quat()[[3,0,1,2]],camera_axes='usd')

    def update(self,now,object_id):
        if now-self.last<.099:return
        import cv2
        self.last=now;self.sequence+=1;self.measurement=None
        rgba=np.asarray(self.camera.get_rgba())
        if rgba.ndim!=3:return
        rgb=rgba[...,:3].astype(np.uint8);depth=self.camera.get_depth()
        if depth is None:return
        r,g,b=rgb.astype(float).transpose(2,0,1)
        mask=(r>g*1.025)&(g>b*1.055)&(r>65)&np.isfinite(depth)&(depth>.1)&(depth<1.2)
        yy,xx=np.where(mask);k=self.camera.get_intrinsics_matrix()
        z=depth[yy,xx];cloud=self.optical_rotation.apply(np.c_[(xx-k[0,2])*z/k[0,0],-(yy-k[1,2])*z/k[1,1],-z])+self.eye
        valid=(np.abs(cloud[:,0])<.30)&(np.abs(cloud[:,1])<.30)&(cloud[:,2]>.08)&(cloud[:,2]<.40)
        mask[:]=False;mask[yy[valid],xx[valid]]=True
        components,count=label(close_mask(mask,11));candidates=[]
        for index,region in enumerate(find_objects(components),start=1):
            if region is None:continue
            y,x=np.where((components[region]==index)&mask[region]);y+=region[0].start;x+=region[1].start
            if len(x)<150:continue
            z=depth[y,x];points=self.optical_rotation.apply(np.c_[(x-k[0,2])*z/k[0,0],-(y-k[1,2])*z/k[1,1],-z])+self.eye
            fitted=fit_carton_top(points)
            if fitted is not None:candidates.append(fitted)
        if len(candidates)==1:
            centre,dimensions,top_points,angle=candidates[0]
            rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            corners=np.array([[x,y] for x in [-.1,.1] for y in [-.1,.1]])@rotation.T+centre[:2]
            lo=np.r_[corners.min(0),centre[2]-.1];hi=np.r_[corners.max(0),centre[2]+.1]
            inside=bool(np.all(lo[:2]>-self.inner/2-.003) and np.all(hi[:2]<self.inner/2+.003) and .002<lo[2]<.021 and hi[2]<.228)
            self.history.append((now,centre.copy()));speed=0.
            if len(self.history)>2:
                times=np.array([t for t,p in self.history]);points=np.array([p for t,p in self.history]);times-=times.mean()
                speed=float(np.linalg.norm(np.sum(times[:,None]*(points-points.mean(0)),axis=0)/np.sum(times**2)))
            self.measurement={'inside':inside,'carton_corner_min_in_tray':lo.tolist(),'carton_corner_max_in_tray':hi.tolist(),
                'carton_position_in_tray':centre.tolist(),'relative_speed_m_s':speed,'samples':len(self.history),
                'source':'actual cargo RGB-D + fixed camera extrinsics + known carton dimensions',
                'simulation_time_s':now,'image_capture_time_s':float(self.camera.get_current_frame()['rendering_time']),'object_id':object_id}
        if self.save_images and self.sequence%10==1:
            folder=self.output/'cargo_tracking_inputs';folder.mkdir(parents=True,exist_ok=True)
            Image.fromarray(rgb).save(folder/f'{self.sequence:06d}.png',compress_level=1)
            np.savez_compressed(folder/f'{self.sequence:06d}.npz',depth=depth,mask=mask)
        self.emit('cargo_rgbd_observation',simulation_time_s=now,candidates=len(candidates),measurement=self.measurement)

    def latest(self,now):
        if self.measurement is None or now-self.measurement['simulation_time_s']>.25 or (self.strict_time and now-self.measurement['image_capture_time_s']>.35):
            return {'inside':False,'source':'cargo RGB-D unavailable or stale','relative_speed_m_s':None}
        return self.measurement.copy()


class ConveyorTracker:
    """Two calibrated views cover the inspection gantry without pose fallback."""
    def __init__(self,emit,output,belt_height=.7753,optimized=False,strict_time=True,inspection_x=-1.25,loading_source=None):
        self.emit=emit
        if loading_source is not None:
            from factory.station_calibration import picking_nest_views
            self.views=[CartonRGBD(emit,Path(output)/('nest_'+str(i)),belt_height,optimized,
                                  strict_time=strict_time,**view)
                        for i,view in enumerate(picking_nest_views(loading_source))]
            return
        self.views=[CartonRGBD(emit,Path(output)/'conveyor_main',belt_height,optimized,strict_time=strict_time),
            CartonRGBD(emit,Path(output)/'conveyor_aux',belt_height,optimized,name='ConveyorAuxRGBD',
                       eye=[-3.5,-2.8,3.4],target=[-1.4,-2.,.8],resolution=(640,384),
                       roi_xy=(inspection_x-.8,max(inspection_x+.5,-.75),-2.4,-1.6),strict_time=strict_time)]
    def update(self,now,object_id):
        for view in self.views:view.update(now,object_id)
    def latest(self,now,object_id):
        observations=[v.latest(now,object_id) for v in self.views]
        observations=[o for o in observations if o is not None]
        if not observations:return None
        if len(observations)>1 and np.linalg.norm(np.asarray(observations[0]['position'])-observations[1]['position'])>.04:
            return None
        return max(observations,key=lambda o:min(o['top_edge_lengths_m']))
    def clear(self):
        for view in self.views:view.history.clear();view.observation=None


class RejectRGBD(CartonRGBD):
    """Observed carton envelope and support height inside a fixed rework cage."""
    def __init__(self,config,emit,output,strict_time=True):
        self.bin_min=np.asarray(config['bin_min']);self.bin_max=np.asarray(config['bin_max'])
        centre=(self.bin_min+self.bin_max)/2
        super().__init__(emit,output,belt_height=self.bin_min[2],optimized=True,name='RejectBinRGBD',
            eye=[*centre[:2],2.2],target=[*centre[:2],self.bin_min[2]],resolution=(640,480),
            roi_xy=(self.bin_min[0],self.bin_max[0],self.bin_min[1],self.bin_max[1]),strict_time=strict_time)
    def fit_surface(self,cloud):
        return fit_bin_carton_face(cloud)

    def placement(self,now,object_id):
        observation=self.latest(now,object_id)
        if observation is None:return {'inside':False,'source':'reject RGB-D unavailable or stale'}
        corners=np.asarray(observation['carton_corners_world'])
        lo,hi=corners.min(0),corners.max(0)
        inside=bool(np.all(lo[:2]-.02>=self.bin_min[:2]) and np.all(hi[:2]+.02<=self.bin_max[:2]) and
                    self.bin_min[2]-.012<lo[2]<self.bin_min[2]+.035 and hi[2]<self.bin_max[2])
        return {'inside':inside,'position':observation['position'],'velocity':observation['velocity'],
                'source':'RGB-D fitted square face, inferred 20 cm carton corners and 2 cm XY margin',
                'carton_corners_world':corners.tolist(),'face_normal_world':observation['face_normal_world'],
                'image_capture_time_s':observation['image_capture_time_s'],'object_id':object_id}
