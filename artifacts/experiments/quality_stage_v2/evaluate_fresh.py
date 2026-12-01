import sys,json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));HERE=Path(__file__).parent
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from src.photo_input import decode_photo
from src.lut_natural import process_jpeg
from src.photo_engine import encode_png
from artifacts.experiments.quality_stage_v2.candidate import correct
assert hashlib.sha256((HERE/'candidate.py').read_bytes()).hexdigest()==json.loads((HERE/'frozen_candidate.json').read_text())['candidate.py']
OUT=ROOT/'data/user_photo_diagnostics/quality-stage-v2/fresh'
records=[]
for item in json.loads((HERE/'fresh_inputs.json').read_text()):
    if item['status']!='downloaded':continue
    path=ROOT/item['path'];rgb,_=decode_photo(path)
    baseline,pixels=process_jpeg(path)
    meta,candidate=correct(rgb)
    dest=OUT/item['id'];dest.mkdir(exist_ok=True)
    for name,array in [('source',rgb),('current',pixels['adjusted']),('candidate',candidate)]:
        (dest/(name+'.png')).write_bytes(encode_png(array))
    records.append(dict(id=item['id'],meta=meta,size=[rgb.shape[1],rgb.shape[0]],new_full=int((np.any(candidate==255,axis=-1)&~np.any(rgb==255,axis=-1)).sum()),new_black=int((np.all(candidate==0,axis=-1)&~np.all(rgb==0,axis=-1)).sum())))
    print(item['id'],meta['wb'],flush=True)
(HERE/'fresh_results.json').write_text(json.dumps(records,indent=2))
for offset in range(0,len(records),4):
    sheet=Image.new('RGB',(1200,300*len(records[offset:offset+4])),'white');draw=ImageDraw.Draw(sheet)
    for row,r in enumerate(records[offset:offset+4]):
        for col,name in enumerate(('source','current','candidate')):
            im=ImageOps.contain(Image.open(OUT/r['id']/(name+'.png')),(395,270));sheet.paste(im,(col*400,row*300+25));draw.text((col*400+3,row*300+5),r['id']+' '+name,fill='black')
    sheet.save(OUT/f'comparison-{offset//4}.jpg',quality=95)
