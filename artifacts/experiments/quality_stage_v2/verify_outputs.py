from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).parent
NEW=ROOT/'data/user_photo_diagnostics/quality-stage-v2';OLD=ROOT/'data/user_photo_diagnostics/practical-stage-v1/evaluation'
records=[]
pairs=[(p.parent.name,p,NEW/p.parent.name/'final.png','development') for p in sorted(OLD.glob('*/decoded.png'))]
for batch,label,filename in [('fresh','regression','final.png'),('second','held-out','candidate.png')]:
    pairs += [(p.parent.name,p,p.parent/filename,label) for p in sorted((NEW/batch).glob('*/source.png'))]
for name,src,dst,split in pairs:
    a=np.asarray(Image.open(src));b=np.asarray(Image.open(dst));assert a.shape==b.shape and a.dtype==b.dtype==np.uint8
    full=int((np.any(b==255,axis=-1)&~np.any(a==255,axis=-1)).sum());black=int((np.all(b==0,axis=-1)&~np.all(a==0,axis=-1)).sum())
    assert full==black==0
    records.append(dict(id=name,split=split,size=[a.shape[1],a.shape[0]],new_full=full,new_black=black,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),output_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),mean_abs_change_codes=float(np.abs(a.astype(float)-b).mean())))
assert len(records)==50
(HERE/'verified_outputs.json').write_text(json.dumps(records,indent=2));print('Verified',len(records),'outputs; no new all-black pixels or full-value channel positions')
