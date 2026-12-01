"""Scene-gated learned chroma correction, without a second global color grade."""
import numpy as np
from src.adaptive_lut import validate_rgb
from src.white_balance import load_wb_model, wb_preview, polynomial, LUMA
from src.scene_policy import analyze_scene, scene_limits
from src.lut_natural import shadow_settings, apply_shadow_lift

VERSION = 'automatic-color-v2.1'


def _endpoint_counts(source, result):
    if (not isinstance(result, np.ndarray) or result.dtype != np.uint8
            or result.shape != source.shape):
        raise ValueError('Final automatic-color output is malformed')
    new_black = int((np.all(result == 0, axis=-1) & ~np.all(source == 0, axis=-1)).sum())
    new_full = int((np.any(result == 255, axis=-1) & ~np.any(source == 255, axis=-1)).sum())
    return new_black, new_full

def correct(rgb, evidence=None, return_base=False):
    validate_rgb(rgb)
    try:
        return _correct(rgb,evidence,return_base)
    except Exception as error:
        meta={'version':VERSION,'wb':'fallback','reason':type(error).__name__+': '+str(error)[:200],
              'shadow_strength':0.,'wb_quantization_restored_pixel_positions':0,
              'final_new_black_pixel_positions':0,'final_new_full_pixel_positions':0}
        return (meta,rgb.copy(),rgb.copy()) if return_base else (meta,rgb.copy())


def _correct(rgb, evidence=None, return_base=False):
    validate_rgb(rgb)
    evidence = analyze_scene(rgb) if evidence is None else evidence
    policy = scene_limits(rgb,evidence)
    meta = {'version':VERSION,'policy':policy,'wb':'preserved','scene_analysis':evidence,
            'wb_quantization_restored_pixel_positions':0}
    result=rgb
    if evidence['status']!='available':
        meta.update(wb='fallback',reason='recognition_unavailable',shadow_strength=0.,
                    final_new_black_pixel_positions=0,final_new_full_pixel_positions=0)
        return (meta,rgb.copy(),rgb.copy()) if return_base else (meta,rgb.copy())
    if evidence['status']=='available':
        views=list(evidence['views'].values())
        subjects=[max(v['subject'],key=v['subject'].get) for v in views]
        # Reuse the existing WB sunset uncertainty margin, not a class prediction.
        near=lambda name: any(v['lighting'][name]>=max(v['lighting'].values())-(.04 if name=='sunset_sunrise' else .02) for v in views)
        supported=all(s in ('people','indoor_room','food','object_still_life') for s in subjects)
        sample=wb_preview(rgb)
        monochrome=float(np.percentile(np.ptp(sample,axis=-1),95))<2/255
        if supported and not monochrome and not near('sunset_sunrise') and not near('night'):
            sample=wb_preview(rgb);session=load_wb_model()
            predicted=session.run(None,{session.get_inputs()[0].name:np.ascontiguousarray(sample.transpose(2,0,1)[None])})[0][0].transpose(1,2,0)
            if predicted.shape!=sample.shape or not np.isfinite(predicted).all():
                raise ValueError('Invalid white-balance prediction')
            coeff,_,rank,sv=np.linalg.lstsq(polynomial(sample),np.clip(predicted,0,1).reshape(-1,3),rcond=1e-6)
            if rank==11 and sv[0]/max(sv[-1],1e-12)<1e6:
                result=np.empty_like(rgb);restored=0
                for row in range(0,len(rgb),128):
                    source=rgb[row:row+128];a=source.astype(np.float32)/255
                    b=np.clip((polynomial(a)@coeff).reshape(a.shape),0,1)
                    delta=b-a;delta-=(delta@LUMA)[...,None]
                    delta*=.65
                    delta*=np.minimum(1,.12/np.maximum(np.abs(delta).max(axis=-1),1e-12))[...,None]
                    ceiling=np.where(np.any(source==255,axis=-1),1.,254/255)
                    room=np.where(delta>0,(ceiling[...,None]-a)/np.maximum(delta,1e-12),np.where(delta<0,a/np.maximum(-delta,1e-12),1))
                    delta*=np.clip(room.min(axis=-1),0,1)[...,None]
                    pixels=np.uint8(np.clip((a+delta)*255+.5,0,255))
                    newly_black=np.all(pixels==0,axis=-1)&~np.all(source==0,axis=-1)
                    restored+=int(newly_black.sum())
                    pixels[newly_black]=source[newly_black]
                    result[row:row+128]=pixels
                meta['wb_quantization_restored_pixel_positions']=restored
                meta['wb']='deepwb_chroma_65pct'
    strength=min(shadow_settings(rgb)['suggested_strength'],policy['limits']['shadow_strength'])
    base=result
    tone,result=apply_shadow_lift(base,strength)
    new_black,new_full=_endpoint_counts(rgb,result)
    if new_black or new_full:
        raise ValueError('Final automatic-color endpoint guard failed')
    meta['final_new_black_pixel_positions']=new_black
    meta['final_new_full_pixel_positions']=new_full
    meta['shadow_strength']=strength
    meta['shadow_adjustment']=tone
    return (meta,base,result) if return_base else (meta,result)


def process_photo(path):
    import hashlib,time
    from pathlib import Path
    from src.photo_input import decode_photo, FORMATS
    start=time.perf_counter();path=Path(path)
    original,profile=decode_photo(path)
    meta,base,adjusted=correct(original,return_base=True)
    shadows=meta.pop('shadow_adjustment',None)
    if shadows is None:
        # Build UI-compatible identity metadata without retrying failed model
        # inference or any nonzero image processing.
        from src.lut_natural import SHADOW_VERSION
        try:
            shadows,identity=apply_shadow_lift(original,0.)
            if (identity.dtype!=np.uint8 or identity.shape!=original.shape
                    or not np.array_equal(identity,original)):
                raise ValueError('Shadow identity fallback was not exact')
        except Exception:
            import hashlib
            digest=hashlib.sha256(np.ascontiguousarray(original)).hexdigest()
            shadows={'version':SHADOW_VERSION,'strength':0.,
                     'size':[original.shape[1],original.shape[0]],
                     'new_black_pixel_fraction':0.,'new_full_channel_fraction':0.,
                     'input_pixels_sha256':digest,'output_pixels_sha256':digest,
                     'seconds':0.,'row_chunk':128,
                     'semantics':'Identity fallback after automatic-color processing error.'}
    semantics='Scene-gated learned chroma correction without a second LUT grade; no sharpening or invented detail.'
    result={'schema_version':1,'input_format':FORMATS[path.suffix.lower()],
            'input_status':'experimental_natural_lut','processing_version':VERSION,
            'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'selected_recipe':VERSION,'output_size':[original.shape[1],original.shape[0]],
            'natural_color':{'natural':{'semantics':semantics}},'automatic_color':meta,
            'shadow_adjustment':dict(shadows,
                                     selection={'suggested_strength':meta['shadow_strength']}),
            'white_balance':{'applied':meta['wb']=='deepwb_chroma_65pct'},
            'jpeg_color':{'embedded_icc_converted_to_srgb':profile,'without_icc':'assumed sRGB'},
            'quality_status':'research beta; sepia/intent and broad preference acceptance unresolved',
            'timing':{'end_to_end_seconds':time.perf_counter()-start}}
    return result,{'original':original,'natural_base':base,'adjusted':adjusted}
