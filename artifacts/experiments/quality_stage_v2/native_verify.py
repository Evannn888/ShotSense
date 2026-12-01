import sys,json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from src.photo_input import decode_photo
from src.automatic_color import process_photo,correct
from src.photo_delivery import PhotoDelivery
from artifacts.experiments.quality_stage_v2.automatic_color_v2_frozen import correct as frozen
OUT=ROOT/'data/user_photo_diagnostics/quality-stage-v2/native';OUT.mkdir(exist_ok=True)
records=[]
# Confirm integration/refactoring changed no held-out pixels.
for p in (ROOT/'data/user_photo_diagnostics/quality-stage-v2/second').glob('second-*.jpg'):
    rgb,_=decode_photo(p);meta,out=correct(rgb)
    expected=np.asarray(Image.open(p.parent/p.stem/'candidate.png'))
    np.testing.assert_array_equal(out,expected)
for name in ('people-1','people-2','sunset-1'):
    path=ROOT/f'data/user_photo_diagnostics/practical-stage-v1/{name}.jpg'
    if not path.exists():
        matches=list((ROOT/'data/user_photo_diagnostics/practical-stage-v1').rglob(name+'.jpg'))
        path=matches[0]
    start=time.perf_counter();result,pixels=process_photo(path)
    delivery=PhotoDelivery(pixels);png=delivery.png()
    import io
    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(png))),pixels['adjusted'])
    zero=PhotoDelivery(pixels,0).png();np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(zero))),pixels['original'])
    (OUT/(name+'.png')).write_bytes(png)
    h,w=pixels['original'].shape[:2]
    sheet=Image.new('RGB',(640,1000),'white');draw=ImageDraw.Draw(sheet)
    for row,(xf,yf) in enumerate(((.5,.4),(.5,.5),(.5,.7))):
        x=max(0,min(w-320,round(w*xf)-160));y=max(0,min(h-320,round(h*yf)-160))
        for col,key in enumerate(('original','adjusted')):
            sheet.paste(Image.fromarray(pixels[key][y:y+320,x:x+320]),(col*320,row*330+10));draw.text((col*320,row*330),key,fill='black')
    sheet.save(OUT/(name+'-crops.jpg'),quality=95)
    records.append(dict(id=name,size=[w,h],seconds=time.perf_counter()-start,png_sha256=hashlib.sha256(png).hexdigest(),meta=result['automatic_color']))
    print(name,w,h,records[-1]['seconds'],flush=True)
(ROOT/'artifacts/experiments/quality_stage_v2/native_verification.json').write_text(json.dumps(records,indent=2))
