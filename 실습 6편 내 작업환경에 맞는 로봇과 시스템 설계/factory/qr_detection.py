"""Multi-scale QR decoding using only actual RGB and previous image corners."""
import cv2
import numpy as np


def decode(rgb, detector, previous=None):
    small=cv2.resize(rgb,(rgb.shape[1]//2,rgb.shape[0]//2),interpolation=cv2.INTER_AREA)
    text,corners,_=detector.detectAndDecode(small)
    if text and corners is not None:
        return text,corners*2.,'half_resolution'
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if previous is not None:
        points=np.asarray(previous).reshape(-1,2)
        lo=points.min(0);hi=points.max(0);margin=np.maximum((hi-lo)*.7,40)
        x0,y0=np.maximum(np.floor(lo-margin),0).astype(int)
        x1,y1=np.minimum(np.ceil(hi+margin),[gray.shape[1],gray.shape[0]]).astype(int)
        if x1-x0>20 and y1-y0>20:
            crop=gray[y0:y1,x0:x1]
            for frame,method in [(crop,'tracked_rgb_crop'),
                                 (cv2.threshold(crop,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1],'tracked_threshold')]:
                text,corners,_=detector.detectAndDecode(frame)
                if text and corners is not None:
                    return text,corners+np.array([x0,y0]),method
    text,corners,_=detector.detectAndDecode(gray)
    return text,corners,'full_resolution'
