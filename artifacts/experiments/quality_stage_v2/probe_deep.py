"""Unrestricted DeepWB reference adaptation; never used by app."""
import sys, json, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image, ImageDraw
from src.white_balance import load_wb_model, wb_preview, polynomial
OUT=ROOT/'data/user_photo_diagnostics/quality-stage-v2'
OUT.mkdir(exist_ok=True)
session=load_wb_model(); records=[]
for path in sorted((ROOT/'data/user_photo_diagnostics/practical-stage-v1/evaluation').glob('*/decoded.png')):
    start=time.perf_counter();rgb=np.asarray(Image.open(path).convert('RGB'))
    sample=wb_preview(rgb)
    pred=session.run(None,{session.get_inputs()[0].name:np.ascontiguousarray(sample.transpose(2,0,1)[None])})[0][0].transpose(1,2,0)
    coeff,_,rank,sv=np.linalg.lstsq(polynomial(sample),np.clip(pred,0,1).reshape(-1,3),rcond=1e-6)
    output=(polynomial(rgb.astype(np.float32)/255)@coeff).reshape(rgb.shape)
    dest=OUT/path.parent.name;dest.mkdir(exist_ok=True)
    Image.fromarray(np.uint8(np.clip(output*255+.5,0,255))).save(dest/'deep.png')
    records.append(dict(id=path.parent.name,seconds=time.perf_counter()-start,rank=int(rank)))
(ROOT/'artifacts/experiments/quality_stage_v2/deep_results.json').write_text(json.dumps(records,indent=2))
print('Completed',len(records))
