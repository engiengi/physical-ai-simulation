"""Classical supervised template baseline, fitted only to calibration RGB."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

def features(image):
    rgb=np.asarray(image.convert('RGB'))
    h,w=rgb.shape[:2]
    roi=rgb[int(h*.15):int(h*.85),int(w*.15):int(w*.85)]
    hsv=cv2.cvtColor(roi,cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,np.array([5,45,40]),np.array([38,255,255]))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return None,{'reason':'no_kraft_colored_object'}
    contour=max(contours,key=cv2.contourArea);area=cv2.contourArea(contour)
    if area<300:return None,{'reason':'insufficient_visible_carton_area','area_px':area}
    x,y,bw,bh=cv2.boundingRect(contour)
    silhouette=np.zeros_like(mask);cv2.drawContours(silhouette,[contour],-1,255,-1)
    patch=roi[y:y+bh,x:x+bw];cut=silhouette[y:y+bh,x:x+bw]
    patch=cv2.resize(patch,(48,48),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    cut=cv2.resize(cut,(48,48),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    edge=cv2.Canny((patch*255).astype(np.uint8),60,140).astype(np.float32)/255.
    # Color/shape templates plus aspect ratio; no IDs, metadata or test labels.
    vector=np.concatenate([(patch*cut[...,None]).ravel(),cut.ravel()*.4,
                           edge.ravel()*.2,np.full(256,bw/bh*.25)])
    return vector,{'bbox_roi':[x,y,bw,bh],'area_px':area,'aspect':bw/bh}

class CartonBaseline:
    def __init__(self,calibration):
        root=Path(calibration);rows=json.loads((root/'ground_truth.json').read_text())
        self.templates=[]
        for row in rows:
            if row['split']!='calibration':raise ValueError('Only calibration rows may fit baseline')
            vector,details=features(Image.open(root/row['image']))
            if vector is None:raise RuntimeError(f'Calibration image unusable: {details}')
            self.templates.append((row['variant'],vector,row['sha256']))
        if {r[0] for r in self.templates}!={'normal','worn','open'}:
            raise ValueError('Three carton reference classes are required')
        self.separation={name:min(float(np.sqrt(np.mean((vector-v)**2)))
            for n1,vector,_ in self.templates if n1==name
            for n2,v,_ in self.templates if n2!=name)
            for name in {n for n,_,_ in self.templates}}

    def predict(self,image):
        vector,details=features(image)
        if vector is None:return {'decision':'uncertain',**details}
        # Compare classes, not two views of the same class, for the margin gate.
        distances=sorted((min(float(np.sqrt(np.mean((vector-v)**2)))
            for n,v,_ in self.templates if n==name),name) for name in self.separation)
        best,name=distances[0];runner_up=distances[1][0]
        margin=(runner_up-best)/max(runner_up,1e-8)
        threshold=.8*self.separation[name]
        uncertain=best>threshold or margin<.12
        return {'decision':'uncertain' if uncertain else 'good' if name=='normal' else 'defect',
                'variant':name,'distance':best,'acceptance_radius':threshold,'margin':margin,
                'distances':dict((n,d) for d,n in distances),**details,
                'method':'classical RGB/contour/edge nearest template; calibration only'}

    def manifest(self):
        return {'reference_sha256':{n:[h for name,_,h in self.templates if name==n] for n in self.separation},
                'interclass_distance':self.separation,'distance_radius_factor':.8,'min_margin':.12,
                'evaluation_images_used_for_fitting':False}
