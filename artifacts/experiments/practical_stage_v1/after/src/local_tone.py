"""Frozen spatial-luminance pilot; no semantic masks or automatic promotion."""
import hashlib
import time

import cv2
import numpy as np

from src.adaptive_lut import validate_rgb
from src.lut_natural import LUMA, shadow_curve

VERSION='spatial-shadow-pilot-v1'


def local_shadow_lift(base, original, strength):
    validate_rgb(base);validate_rgb(original)
    if base.shape!=original.shape:raise ValueError('Spatial source dimensions differ')
    shadow_curve(np.array([0.],dtype=np.float32),strength)
    started=time.perf_counter();h,w=original.shape[:2]
    factor=min(1,512/max(h,w));size=(max(1,round(w*factor)),max(1,round(h*factor)))
    small=cv2.resize(original,size,interpolation=cv2.INTER_AREA).astype(np.float32)/255
    field=cv2.bilateralFilter(small@LUMA,9,.10,12)
    weight=np.clip((.45-field)/.35,0,1)
    output=base.copy()
    # Keep only the small field and a native-width strip; no full float32 mask.
    xs=np.maximum((np.arange(w,dtype=np.float32)+.5)*size[0]/w-.5,0)
    for row in range(0,h,128) if strength else ():
        end=min(row+128,h)
        ys=np.maximum((np.arange(row,end,dtype=np.float32)+.5)*size[1]/h-.5,0)
        local=cv2.remap(weight,np.broadcast_to(xs,(end-row,w)),
                        np.broadcast_to(ys[:,None],(end-row,w)),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        a=base[row:end].astype(np.float32)/255;y=a@LUMA
        target=y+local*(shadow_curve(y,strength)-y)
        ceiling=np.where(np.any(base[row:end]==255,axis=-1),1.,254/255)
        gain=np.minimum(target/np.maximum(y,1e-7),ceiling/np.maximum(a.max(axis=-1),1e-7))
        output[row:end]=(np.clip(a*gain[...,None],0,1)*255+.5).astype(np.uint8)
        if np.any(output[row:end]<base[row:end]):raise ValueError('Spatial tone unexpectedly darkened the base')
    if (np.any(np.all(output==0,axis=-1)&~np.all(base==0,axis=-1))
        or np.any(np.any(output==255,axis=-1)&~np.any(base==255,axis=-1))):
        raise ValueError('Spatial endpoint guard failed')
    return {'version':VERSION,'strength':float(strength),'size':[w,h],
            'field_size':list(size),'weight_range':[float(weight.min()),float(weight.max())],
            'output_pixels_sha256':hashlib.sha256(output).hexdigest(),'seconds':time.perf_counter()-started,
            'semantics':'Source-only spatial luminance weighting of scene-limited shadow lift; no semantic segmentation, white-balance correction, sharpening or restored detail.'},output
