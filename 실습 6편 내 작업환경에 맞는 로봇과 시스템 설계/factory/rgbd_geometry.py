"""Geometry from observed depth points only; no simulator/object access."""
import numpy as np
import cv2


def close_mask(mask,size):
    # Same zero-border binary closing as scipy.ndimage, using ARM-optimized CV.
    return cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,
        np.ones((size,size),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)


def fit_carton_top(cloud):
    """Require a sufficiently complete, horizontal 20 cm carton top surface."""
    if len(cloud)<60:return None
    height=float(np.percentile(cloud[:,2],90))
    top=cloud[np.abs(cloud[:,2]-height)<.012]
    if len(top)<50:return None
    rect=cv2.minAreaRect(top[:,:2].astype(np.float32));dimensions=np.array(rect[1])
    # A rotated, partially occluded square can have a large axis-aligned box
    # despite missing much of one edge. Its oriented edge lengths expose that.
    if not (np.all(dimensions>.175) and np.all(dimensions<.235)):return None
    centre=np.r_[rect[0],height-.1]
    return centre,dimensions,len(top),float(np.radians(rect[2]))


def fit_bin_carton_face(cloud):
    """Fit a visible near-horizontal square face and infer a known 20 cm carton.

    Uses only measured depth points. Unlike the conveyor's horizontal-top fit,
    the rework-bin observer allows a tilted resting carton. Missing face area,
    ambiguous components or a wall-like plane still produce no observation.
    """
    if len(cloud)<80:return None
    rng=np.random.default_rng(731)
    sample=cloud[rng.choice(len(cloud),min(1600,len(cloud)),replace=False)]
    best=None;best_count=0
    for _ in range(96):
        a,b,c=sample[rng.choice(len(sample),3,replace=False)]
        normal=np.cross(b-a,c-a);length=np.linalg.norm(normal)
        if length<1e-8:continue
        normal/=length
        if normal[2]<0:normal=-normal
        if normal[2]<.85:continue
        inliers=np.abs((sample-a)@normal)<.004
        count=int(inliers.sum())
        if count>best_count:best_count=count;best=(a,normal)
    if best is None or best_count<max(60,len(sample)*.45):return None
    points=cloud[np.abs((cloud-best[0])@best[1])<.004]
    origin=points.mean(0)
    _,_,vh=np.linalg.svd(points-origin,full_matrices=False)
    normal=vh[-1]
    if normal[2]<0:normal=-normal
    if normal[2]<.85:return None
    u=vh[0];v=np.cross(normal,u)
    coords=np.c_[(points-origin)@u,(points-origin)@v]
    rect=cv2.minAreaRect(coords.astype(np.float32));dimensions=np.array(rect[1])
    if not(np.all(dimensions>.175) and np.all(dimensions<.235)):return None
    # Known physical dimensions reconstruct the occluded lower face. Retain
    # the fitted centre/orientation; do not use simulator pose or bin occupancy.
    nominal=(rect[0],(.20,.20),rect[2])
    uv=cv2.boxPoints(nominal)
    top=origin+uv[:,0,None]*u+uv[:,1,None]*v
    corners=np.r_[top,top-.20*normal]
    centre=top.mean(0)-.10*normal
    return {'position':centre,'dimensions':dimensions,'top_points':len(points),
            'yaw':float(np.arctan2(u[1],u[0])),
            'carton_corners_world':corners.tolist(),'face_normal_world':normal.tolist(),
            'plane_residual_p95_m':float(np.percentile(np.abs((points-origin)@normal),95)),
            'source':'calibrated RGB-D tilted square face + known 20 cm carton depth'}
