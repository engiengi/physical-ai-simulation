"""Saved LiDAR map + live scan obstacle planning for a velocity-conditioned RL policy.

No simulator robot/obstacle positions enter this planner. This conventional A*
layer produces a local navigation target; the original learned Go2 controller
still produces every joint target. Unknown map cells are not traversable.
"""
import heapq
import math
from pathlib import Path
import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt, binary_dilation


class PatrolPlanner:
    def __init__(self, map_yaml, calibration, localization, emit, output, radius=.62):
        self.localization=localization;self.emit=emit;self.output=Path(output)/'patrol_plans'
        self.output.mkdir(parents=True,exist_ok=True)
        f=Path(map_yaml);meta=yaml.safe_load(f.read_text())
        pixels=np.flipud(np.asarray(Image.open(f.parent/meta['image']).convert('L')))
        occupancy=(pixels/255. if meta.get('negate',0) else 1.-pixels/255.)
        self.blocked=occupancy>=meta['free_thresh']
        self.res=float(meta['resolution']);self.origin=np.asarray(meta['origin'][:2])
        if abs(meta['origin'][2])>1e-8:raise ValueError('Nonzero grid origin rotation requires explicit transform')
        yaw=calibration.get('map_to_world_yaw_rad',0.);c,s=math.cos(yaw),math.sin(yaw)
        self.rotation=np.array([[c,-s],[s,c]]);self.translation=np.asarray(calibration.get('map_to_world_translation_m',[0.,0.]))
        self.radius=radius;self.static_clearance=distance_transform_edt(~self.blocked)*self.res
        cells=math.ceil(radius/self.res);yy,xx=np.mgrid[-cells:cells+1,-cells:cells+1]
        self.disc=(xx**2+yy**2)*self.res**2<=radius**2
        self.observed_at=np.full(self.blocked.shape,-100.,float)
        self.last_scan=-1.;self.last_plan=-100.;self.path=[];self.sequence=0;self.goal=None
        emit('patrol_planner_configuration',algorithm='8-connected A* with no diagonal corner cutting',
             map=str(f),inflation_radius_m=radius,live_obstacle_persistence_s=3.,
             control_input='saved observed occupancy and timestamped scan in estimated pose',
             ground_truth_control=False,joint_policy_override=False)

    def grid(self,world):
        xy=(np.asarray(world)-self.translation)@self.rotation
        return np.floor((xy-self.origin)/self.res).astype(int)

    def world(self,cells):
        xy=(np.asarray(cells)+.5)*self.res+self.origin
        return xy@self.rotation.T+self.translation

    def target(self,position,goal,now):
        scan=self.localization.planner_scan
        if scan is None or now-scan['stamp']>.6:return np.asarray(position),True
        if scan['stamp']>self.last_scan:
            self.last_scan=scan['stamp'];cells=self.grid(scan['points'])
            valid=(cells[:,0]>=0)&(cells[:,0]<self.blocked.shape[1])&(cells[:,1]>=0)&(cells[:,1]<self.blocked.shape[0])
            cells=cells[valid];self.observed_at[cells[:,1],cells[:,0]]=now
        if now-self.last_plan>=.5 or self.goal is None or np.linalg.norm(np.asarray(goal)-self.goal)>.01:
            self.last_plan=now;self.goal=np.asarray(goal).copy()
            blocked=(self.static_clearance<self.radius)|binary_dilation(now-self.observed_at<3.,structure=self.disc)
            self.path=self.search(blocked,self.grid(position),self.grid(goal))
            self.sequence+=1
            row={'simulation_time_s':now,'sequence':self.sequence,'goal':self.goal.tolist(),
                 'estimated_start':np.asarray(position).tolist(),'path_world_xy':self.path,
                 'status':'planned' if self.path else 'no_safe_path','ground_truth_used':False}
            import json
            (self.output/f'{self.sequence:05d}.json').write_text(json.dumps(row))
            self.emit('patrol_path_planned',**row)
        if not self.path:return np.asarray(position),True
        path=np.asarray(self.path);closest=int(np.argmin(np.linalg.norm(path-position,axis=1)))
        target=path[closest];length=0.
        for point in path[closest+1:]:
            length+=float(np.linalg.norm(point-target));target=point
            # Short tracking lookahead preserves the planned crate clearance;
            # the original 0.8 m shortcut cut an inflated corner in trial01.
            if length>=.35:break
        return target,False

    def search(self,blocked,start,goal):
        height,width=blocked.shape
        def inside(p):return 0<=p[0]<width and 0<=p[1]<height
        start=tuple(start);goal=tuple(goal)
        if not inside(start) or not inside(goal) or blocked[goal[1],goal[0]]:return []
        # The robot may be within an inflation margin after localization noise.
        # Permit leaving its starting cell; never erase nearby obstacles.
        queue=[(math.dist(start,goal),0.,start)];cost={start:0.};previous={}
        directions=[(x,y) for x in [-1,0,1] for y in [-1,0,1] if x or y]
        while queue:
            _,g,node=heapq.heappop(queue)
            if g>cost[node]+1e-9:continue
            if node==goal:
                route=[node]
                while node!=start:node=previous[node];route.append(node)
                return self.world(route[::-1]).tolist()
            for dx,dy in directions:
                nxt=(node[0]+dx,node[1]+dy)
                if not inside(nxt) or blocked[nxt[1],nxt[0]]:continue
                if dx and dy and (blocked[node[1],nxt[0]] or blocked[nxt[1],node[0]]):continue
                ng=g+math.hypot(dx,dy)
                if ng<cost.get(nxt,float('inf')):
                    cost[nxt]=ng;previous[nxt]=node
                    heapq.heappush(queue,(ng+math.dist(nxt,goal),ng,nxt))
        return []
