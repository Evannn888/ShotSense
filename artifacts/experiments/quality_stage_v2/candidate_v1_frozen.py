"""Development-only automatic color correction; no default promotion."""
import numpy as np
from src.white_balance import load_wb_model, wb_preview, polynomial, LUMA
from src.scene_policy import analyze_scene, scene_limits
from src.lut_natural import shadow_settings, apply_shadow_lift

def correct(rgb, evidence=None):
    evidence = analyze_scene(rgb) if evidence is None else evidence
    policy = scene_limits(rgb,evidence)
    meta = {'policy':policy,'wb':'preserved'}
    result=rgb
    if evidence['status']=='available':
        views=list(evidence['views'].values())
        subjects=[max(v['subject'],key=v['subject'].get) for v in views]
        near=lambda name: any(v['lighting'][name]>=max(v['lighting'].values())-.02 for v in views)
        supported=all(s in ('people','indoor_room','food','object_still_life') for s in subjects)
        if supported and not near('sunset_sunrise') and not near('night'):
            sample=wb_preview(rgb);session=load_wb_model()
            predicted=session.run(None,{session.get_inputs()[0].name:np.ascontiguousarray(sample.transpose(2,0,1)[None])})[0][0].transpose(1,2,0)
            coeff,_,rank,sv=np.linalg.lstsq(polynomial(sample),np.clip(predicted,0,1).reshape(-1,3),rcond=1e-6)
            if rank==11 and sv[0]/max(sv[-1],1e-12)<1e6:
                result=np.empty_like(rgb)
                for row in range(0,len(rgb),128):
                    source=rgb[row:row+128];a=source.astype(np.float32)/255
                    b=np.clip((polynomial(a)@coeff).reshape(a.shape),0,1)
                    delta=b-a;delta-=(delta@LUMA)[...,None]
                    delta*=.65
                    delta*=np.minimum(1,.12/np.maximum(np.abs(delta).max(axis=-1),1e-12))[...,None]
                    ceiling=np.where(np.any(source==255,axis=-1),1.,254/255)
                    room=np.where(delta>0,(ceiling[...,None]-a)/np.maximum(delta,1e-12),np.where(delta<0,a/np.maximum(-delta,1e-12),1))
                    delta*=np.clip(room.min(axis=-1),0,1)[...,None]
                    result[row:row+128]=np.uint8(np.clip((a+delta)*255+.5,0,255))
                meta['wb']='deepwb_chroma_65pct'
    strength=min(shadow_settings(rgb)['suggested_strength'],policy['limits']['shadow_strength'])
    tone,result=apply_shadow_lift(result,strength)
    meta['shadow_strength']=strength
    return meta,result
