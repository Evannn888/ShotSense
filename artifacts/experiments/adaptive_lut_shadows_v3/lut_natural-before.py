"""Restrained source-adaptive color with monotone tone and dark-detail protection."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from src.adaptive_lut import adjust_rgb, validate_rgb

VERSION = 'natural-adaptive-lut-v1'
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)


def smoothstep(low, high, values):
    x = np.clip((values-low)/(high-low), 0, 1)
    return x*x*(3-2*x)


def natural_settings(original, adjusted):
    validate_rgb(original); validate_rgb(adjusted)
    if original.shape != adjusted.shape: raise ValueError('Natural LUT dimensions differ')
    h,w = original.shape[:2]
    a = original[::max(1,(h+255)//256),::max(1,(w+255)//256)].astype(np.float32)/255
    b = adjusted[::max(1,(h+255)//256),::max(1,(w+255)//256)].astype(np.float32)/255
    ay,by = a@LUMA,b@LUMA
    delta = (b-by[...,None])-(a-ay[...,None])
    change = float(np.percentile(np.max(np.abs(delta),axis=-1),95))
    shadow = float(np.percentile(ay,30))
    # ponytail: sampled scene statistics cannot identify artistic intent; keep this opt-in.
    return {'color_strength': min(.35,.04/max(change,.04)),
            'tone_lift': .15*float(np.clip((.35-shadow)/.25,0,1)),
            'sample_color_change_p95': change, 'sample_luminance_q30': shadow,
            'sample_size': [a.shape[1],a.shape[0]]}


def protect_rgb(original, adjusted):
    """Keep pretrained color changes bounded; use an independent non-darkening tone curve."""
    started = time.perf_counter(); settings = natural_settings(original,adjusted)
    output = np.empty_like(original)
    new_black = new_full = 0; minimum_shadow_delta = 0.
    for row in range(0,len(original),128):
        source = original[row:row+128]; a = source.astype(np.float32)/255
        b = adjusted[row:row+128].astype(np.float32)/255
        y,by = a@LUMA,b@LUMA
        color = a-y[...,None]
        mask = (smoothstep(.03,.25,y)*(1-smoothstep(.75,.98,y))
                *smoothstep(0,.08,np.ptp(a,axis=-1)))
        change = ((b-by[...,None])-color)*(settings['color_strength']*mask[...,None])
        change *= np.minimum(1,.05/np.maximum(np.max(np.abs(change),axis=-1),1e-7))[...,None]
        color += change
        headroom = np.where(np.any(source==255,axis=-1),1.,254/255).astype(np.float32)
        target_y = np.minimum(y+settings['tone_lift']*y*(1-y)**2,headroom)
        room = np.where(color>0,(headroom-target_y)[...,None]/np.maximum(color,1e-7),
                        np.where(color<0,target_y[...,None]/np.maximum(-color,1e-7),1))
        scale = np.clip(np.min(room,axis=-1),0,1)
        pixels = ((np.clip(target_y[...,None]+color*scale[...,None],0,1)*255)+.5).astype(np.uint8)
        output[row:row+128] = pixels
        new_black += int((np.all(pixels==0,axis=-1)&~np.all(source==0,axis=-1)).sum())
        new_full += int((np.any(pixels==255,axis=-1)&~np.any(source==255,axis=-1)).sum())
        shadow = y<=.35
        if np.any(shadow):
            minimum_shadow_delta = min(minimum_shadow_delta,float(((pixels.astype(np.float32)-source)@LUMA)[shadow].min()))
    count = original.shape[0]*original.shape[1]
    if new_black or new_full or minimum_shadow_delta < -.501:
        raise ValueError('Natural LUT protection failed')
    metadata = {'version':VERSION,'settings':settings,'size':[original.shape[1],original.shape[0]],
        'new_black_pixel_fraction':new_black/count,'new_full_channel_fraction':new_full/count,
        'minimum_shadow_luminance_delta_codes':minimum_shadow_delta,'row_chunk':128,
        'input_pixels_sha256':hashlib.sha256(np.ascontiguousarray(original)).hexdigest(),
        'output_pixels_sha256':hashlib.sha256(np.ascontiguousarray(output)).hexdigest(),
        'seconds':time.perf_counter()-started,'shadow_protection':True,'neutral_color_protection':True,
        'semantics':'Bounded global display-sRGB color change with independent monotone mild brightness; not semantic masks, camera Kelvin/EV, denoising, sharpening or reconstructed detail.'}
    return metadata,output


def adjust_natural_rgb(rgb, model=None):
    started = time.perf_counter()
    pretrained,raw = adjust_rgb(rgb,model)
    protection,adjusted = protect_rgb(rgb,raw)
    return {'pretrained':pretrained,'natural':protection,'seconds':time.perf_counter()-started},adjusted


def process_jpeg(path):
    from src.jpeg_inference import decode_jpeg
    started = time.perf_counter(); path = Path(path)
    original,profile = decode_jpeg(path)
    metadata,adjusted = adjust_natural_rgb(original)
    result = {'schema_version':1,'input_format':'JPEG','input_status':'experimental_natural_lut',
        'processing_version':VERSION,'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'selected_recipe':'natural-color','natural_color':metadata,'output_size':metadata['natural']['size'],
        'jpeg_color':{'embedded_icc_converted_to_srgb':profile,'without_icc':'assumed sRGB'},
        'quality_status':'experimental; independent personal-photo preference acceptance pending',
        'timing':{'end_to_end_seconds':time.perf_counter()-started}}
    return result,{'original':original,'adjusted':adjusted}


if __name__=='__main__':
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jpeg',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--preview-source',type=Path,required=True)
    args = parser.parse_args(); torch.set_num_threads(1)
    result,pixels = process_jpeg(args.jpeg)
    np.savez_compressed(args.preview_source,**pixels)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
