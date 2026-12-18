"""2D scan-to-saved-map localization. Inputs are LaserScan and a known start prior.

No simulator pose is accepted by the estimator. This is localization against an
existing SLAM map, not a claim of new Go2 SLAM or unknown-environment exploration.
"""
import math
import time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates, binary_erosion
from scipy.optimize import least_squares
import yaml


class ScanMapLocalizer:
    def __init__(self, map_yaml, initial_world_pose, calibration=None):
        from factory.map_frames import world_to_map
        path=Path(map_yaml);meta=yaml.safe_load(path.read_text())
        pixels=np.flipud(np.asarray(Image.open(path.parent/meta['image']).convert('L')))
        occupied=pixels<80
        occupied=occupied & ~binary_erosion(occupied)
        self.field=np.minimum(distance_transform_edt(~occupied)*meta['resolution'],1.5)
        self.resolution=meta['resolution'];self.origin=np.array(meta['origin'][:2])
        self.calibration=calibration
        self.offset_yaw=(calibration or {}).get('map_to_world_yaw_rad',0.)
        self.offset=np.array((calibration or {}).get('map_to_world_translation_m',[0.,0.]))
        self.pose=np.array([*world_to_map(initial_world_pose[:2],calibration),initial_world_pose[2]-self.offset_yaw])
        self.last_stamp=None;self.last_good_stamp=None;self.velocity=np.zeros(3);self.last_result=None

    def residual(self,pose,points):
        c,s=np.cos(pose[2]),np.sin(pose[2]);rotation=np.array([[c,-s],[s,c]])
        xy=(points@rotation.T+pose[:2]-self.origin)/self.resolution
        return map_coordinates(self.field,[xy[:,1],xy[:,0]],order=1,mode='constant',cval=1.5)

    def update(self,ranges,angle_min,angle_increment,stamp):
        if stamp<.5:return None
        if self.last_stamp is not None and stamp<=self.last_stamp:return None
        started=time.perf_counter()
        distances=np.asarray(ranges);angles=angle_min+np.arange(len(distances))*angle_increment
        valid=np.isfinite(distances)&(distances>.4)&(distances<25.)
        points=np.column_stack([distances[valid]*np.cos(angles[valid]),distances[valid]*np.sin(angles[valid])])
        points=points[::max(1,len(points)//360)]
        dt=0. if self.last_stamp is None else min(.5,stamp-self.last_stamp)
        predicted=self.pose+self.velocity*dt
        if len(points)<35:
            self.last_stamp=stamp
            return {'accepted':False,'reason':'insufficient scan returns','points':len(points),'stamp_s':stamp}
        bound=np.array([.5,.5,.2])
        result=least_squares(lambda p:np.r_[self.residual(p,points),.08*(p-predicted)],predicted,
                             bounds=(predicted-bound,predicted+bound),loss='soft_l1',f_scale=.08,
                             diff_step=.001,max_nfev=35)
        residual=self.residual(result.x,points)
        median=float(np.median(residual));fraction=float(np.mean(residual<.25))
        accepted=bool(median<.22 and fraction>.55)
        if accepted:
            if dt>0:
                observed=(result.x-self.pose)/dt
                observed[:2]=np.clip(observed[:2],-1.5,1.5);observed[2]=np.clip(observed[2],-1.2,1.2)
                self.velocity=.5*self.velocity+.5*observed
            self.pose=result.x;self.last_good_stamp=stamp
        self.last_stamp=stamp
        self.last_result={'accepted':accepted,'stamp_s':stamp,'map_xy_yaw':self.pose.tolist(),
                          'world_xy_yaw':self.world_pose().tolist(),'points':len(points),
                          'median_residual_m':median,'inlier_fraction':fraction,
                          'computation_ms':(time.perf_counter()-started)*1000}
        return self.last_result

    def world_pose(self):
        c,s=math.cos(self.offset_yaw),math.sin(self.offset_yaw)
        xy=np.array([[c,-s],[s,c]])@self.pose[:2]+self.offset
        return np.array([*xy,self.pose[2]+self.offset_yaw])

    def valid(self,now):
        return self.last_good_stamp is not None and 0<=now-self.last_good_stamp<.6
