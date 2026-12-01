import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from artifacts.experiments.quality_stage_v2.candidate import correct
OUT=ROOT/'data/user_photo_diagnostics/quality-stage-v2';OLD=ROOT/'data/user_photo_diagnostics/practical-stage-v1/evaluation'
records=[]
for path in sorted(OLD.glob('*/decoded.png')):
    start=time.perf_counter();rgb=np.asarray(Image.open(path).convert('RGB'))
    evidence=json.loads((path.parent/'record.json').read_text())['scene']['scene_analysis']
    meta,out=correct(rgb,evidence)
    Image.fromarray(out).save(OUT/path.parent.name/'candidate.png')
    records.append(dict(id=path.parent.name,meta=meta,seconds=time.perf_counter()-start))
    print(path.parent.name,meta['wb'],meta['shadow_strength'],flush=True)
(ROOT/'artifacts/experiments/quality_stage_v2/candidate_results.json').write_text(json.dumps(records,indent=2))
for group in ('people','indoor','backlight','night','sunset','landscape'):
    sheet=Image.new('RGB',(1200,1350),'white');draw=ImageDraw.Draw(sheet)
    for row in range(5):
        name=f'{group}-{row+1}'
        for col,(label,path) in enumerate([('Source',OLD/name/'decoded.png'),('Current',OLD/name/'default.png'),('Scene beta',OLD/name/'scene.png'),('Candidate',OUT/name/'candidate.png')]):
            im=ImageOps.contain(Image.open(path),(295,240));sheet.paste(im,(col*300,row*270+25));draw.text((col*300+3,row*270+5),name+' '+label,fill='black')
    sheet.save(OUT/(group+'-candidate.jpg'),quality=95)
