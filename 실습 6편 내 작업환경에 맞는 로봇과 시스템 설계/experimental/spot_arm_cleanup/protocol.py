"""Pure geometric and API safety checks; no simulator or model dependencies."""
import numpy as np


def response_text(raw, calls):
    """Display model text without treating prose/JSON as an executable tool call."""
    import json
    if isinstance(raw.get('output_text'), str) and raw['output_text'].strip():
        return raw['output_text']
    texts=[]
    for item in raw.get('outputs', raw.get('steps', [])):
        if item.get('type')=='text':
            texts.append(item.get('text',''))
        elif item.get('type')=='model_output':
            texts.extend(part.get('text','') for part in item.get('content',[])
                         if part.get('type')=='text')
    return '\n'.join(texts) or json.dumps(calls, ensure_ascii=True)

def pixel(point,height,width):
    if not isinstance(point,(list,tuple)) or len(point)!=2 or any(isinstance(x,bool) for x in point):
        raise ValueError('point must have two numeric [y,x] coordinates')
    value=np.asarray(point,dtype=float)
    if not np.isfinite(value).all() or np.any((value<0)|(value>1000)):raise ValueError('point outside normalized image')
    return int(round(value[0]*(height-1)/1000)),int(round(value[1]*(width-1)/1000))

def unproject(point,depth,intrinsics,position,rotation):
    y,x=pixel(point,*depth.shape);z=float(depth[y,x])
    if not np.isfinite(z) or not .05<z<3.:raise ValueError('No valid depth at selected pixel')
    k=np.asarray(intrinsics);ray=np.array([(x-k[0,2])*z/k[0,0],(y-k[1,2])*z/k[1,1],z])
    return np.asarray(position)+np.asarray(rotation)@ray,(y,x),z

def floor_target_allowed(local,world_z):
    return bool(.35<local[0]<1.05 and abs(local[1])<.35 and -.02<world_z<.20)

def pickup_alignment_needed(local):
    """Use a comfortable pickup workspace, not the outer IK limit."""
    return not (.66 < local[0] < .88 and abs(local[1]) < .12)

def approach_pose(target, position, rotation, survey_dock):
    """Short, bounded approach from an RGB-D target; never takes object truth.

    This service cell has a surveyed, unobstructed walking strip. It is not a
    dynamic-obstacle navigation planner. A fresh RGB-D observation is mandatory
    after locomotion; this target must not be reused for grasping.
    """
    target, position, rotation = map(np.asarray, (target, position, rotation))
    local = rotation.T @ (target-position)
    if not (.4 < local[0] < 1.5 and abs(local[1]) < .55 and -.02 < target[2] < .20):
        raise ValueError('Selected target is outside the visible service-floor workspace')
    # Keep the surveyed aisle heading while translating sideways to the
    # observed scrap. Small point turns followed by the support-posture blend
    # otherwise leave a lateral grasp error on this loaded quadruped.
    yaw = float(survey_dock[2])
    goal = target[:2] - .78*np.array([np.cos(yaw), np.sin(yaw)])
    if np.linalg.norm(goal-position[:2]) > .65 or np.linalg.norm(goal-np.asarray(survey_dock[:2])) > .55:
        raise ValueError('Approach exceeds the surveyed clear service area')
    return [*goal.tolist(), yaw]

def snapshot_pose_valid(position, rotation, captured_position, captured_rotation):
    delta = np.asarray(captured_rotation).T @ np.asarray(rotation)
    angle = np.arccos(np.clip((np.trace(delta)-1)/2, -1, 1))
    return bool(np.linalg.norm(np.asarray(position)-captured_position) < .08 and angle < .10)


def vertical_grasp_clearance(target, depth, intrinsics, position, rotation):
    """Check observed obstacles beside the vertical pickup corridor.

    No segmentation IDs/object transforms. Unknown/non-finite depth cannot
    establish free space. This is a local clearance check, not full arm planning.
    """
    depth=np.asarray(depth);k=np.asarray(intrinsics);target=np.asarray(target)
    yy,xx=np.mgrid[0:depth.shape[0]:3,0:depth.shape[1]:3]
    z=depth[yy,xx];valid=np.isfinite(z)&(z>.05)&(z<3.)
    x,y,z=xx[valid],yy[valid],z[valid]
    cloud=np.column_stack([(x-k[0,2])*z/k[0,0],(y-k[1,2])*z/k[1,1],z])
    cloud=cloud@np.asarray(rotation).T+np.asarray(position)
    horizontal=np.linalg.norm(cloud[:,:2]-target[:2],axis=1)
    near=(horizontal<.13)&(cloud[:,2]>-.02)&(cloud[:,2]<.6)
    obstruction=near&(cloud[:,2]>.17)
    return {'clear':bool(np.count_nonzero(near)>=12 and np.count_nonzero(obstruction)<6),
            'nearby_depth_points':int(np.count_nonzero(near)),
            'obstacle_points':int(np.count_nonzero(obstruction)),
            'radius_m':.13,'obstacle_height_m':.17,'source':'current RGB-D cloud'}


def cargo_surface_grasp(point, depth, intrinsics, position, rotation, support_z, *, workspace=None):
    """Estimate the selected top surface's center and narrow grasp axis.

    The API chooses the object. A connected depth patch supplies geometry;
    object names, instance masks and simulator object poses are not inputs.
    Calibrated tray patches refine the center separately from axis confidence.
    Small or displaced patches keep the original pointing target.
    """
    import cv2
    target, (py,px), _ = unproject(point,depth,intrinsics,position,rotation)
    depth=np.asarray(depth);k=np.asarray(intrinsics)
    yy,xx=np.mgrid[:depth.shape[0],:depth.shape[1]]
    z=np.where(np.isfinite(depth),depth,0.)
    rays=np.stack([(xx-k[0,2])*z/k[0,0],(yy-k[1,2])*z/k[1,1],z],axis=-1)
    cloud=rays@np.asarray(rotation).T+np.asarray(position)
    radius=.14 if workspace is not None else .09
    mask=((z>.05)&(z<3.)&(cloud[:,:,2]>support_z+.018)
          &(np.abs(cloud[:,:,2]-target[2])<.018)
          &(np.linalg.norm(cloud[:,:,:2]-target[:2],axis=-1)<radius))
    if workspace is not None:
        # The calibrated tray interior excludes its raised rim. A rim can be
        # connected to the selected object in a depth-height mask and otherwise
        # displace both its apparent center and its PCA grasp axis.
        origin,frame,half_extent=map(np.asarray,workspace)
        if origin.shape!=(3,) or frame.shape!=(3,3) or half_extent.shape!=(2,):
            raise ValueError('Invalid calibrated grasp workspace')
        if not all(np.isfinite(v).all() for v in (origin,frame,half_extent)) or np.any(half_extent<=0):
            raise ValueError('Non-finite/empty calibrated grasp workspace')
        local=(cloud-origin)@frame
        mask&=np.all(np.abs(local[...,:2])<half_extent,axis=-1)
        if not mask[py,px]:raise ValueError('Select material inside the tray, away from its rim')
    _,labels=cv2.connectedComponents(mask.astype(np.uint8),connectivity=8)
    label=labels[py,px]
    points=cloud[labels==label] if label else np.empty((0,3))
    result={'target':target.tolist(),'yaw_world':None,'surface_points':len(points),
            'source':'API selected connected top-surface RGB-D patch','refined':False,
            'calibrated_workspace_mask':workspace is not None}
    if workspace is not None:
        result['workspace']={'origin':origin.tolist(),'rotation':frame.tolist(),
                             'half_extent_m':half_extent.tolist(),'source':'calibrated carrier interior and captured robot pose'}
    if len(points)<30:return result
    low,high=np.percentile(points[:,:2],[5,95],axis=0)
    center=(low+high)/2
    if np.linalg.norm(center-target[:2])>.04:return result
    values,vectors=np.linalg.eigh(np.cov(points[:,:2].T))
    ratio=float(values[1]/max(values[0],1e-9))
    result['axis_variance_ratio']=ratio
    if workspace is not None:
        projected=(points[:,:2]-center)@vectors
        spans=np.diff(np.percentile(projected,[5,95],axis=0),axis=0)[0]
        result['principal_surface_spans_m']=spans.tolist()
        # Do not confuse a long, well-observed scrap with an unreliable axis.
        # The old ratio>8 cutoff discarded both its center and orientation,
        # leaving edge-selected pixels at the tray wall. Require a finite-width
        # surface instead; a narrow line/rim still cannot establish a grasp.
        if not (.010<spans[0]<.12 and spans[0]<=spans[1]<.15):return result
        result['center_shift_m']=float(np.linalg.norm(center-target[:2]))
        target[:2]=center
        result.update(target=target.tolist(),refined=True)
        if ratio>=1.35:
            minor=vectors[:,0]
            result['yaw_world']=float(np.arctan2(minor[1],minor[0]))
        return result
    # A near-circular patch has no reliable principal grasp direction.
    if ratio<1.35 or ratio>8.:return result
    target[:2]=center
    minor=vectors[:,0]
    result.update(target=target.tolist(),yaw_world=float(np.arctan2(minor[1],minor[0])),refined=True)
    return result
