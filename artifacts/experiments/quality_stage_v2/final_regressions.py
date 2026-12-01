import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));HERE=Path(__file__).parent
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from src.automatic_color import correct
from src.photo_input import decode_photo
OUT=ROOT/'data/user_photo_diagnostics/quality-stage-v2/fresh'
rows=[]
for item in json.loads((HERE/'fresh_inputs.json').read_text()):
    if item['status']!='downloaded':continue
    rgb,_=decode_photo(ROOT/item['path']);meta,out=correct(rgb)
    Image.fromarray(out).save(OUT/item['id']/'final.png');rows.append({'id':item['id'],'meta':meta})
(HERE/'first_batch_final_regression.json').write_text(json.dumps(rows,indent=2))
# Keep the rejected candidate alongside the repair.
name='fresh-sunset-2';sheet=Image.new('RGB',(1200,330),'white');draw=ImageDraw.Draw(sheet)
for c,label in enumerate(('source','candidate','final')):
    im=ImageOps.contain(Image.open(OUT/name/(label+'.png')),(395,300));sheet.paste(im,(c*400,25));draw.text((c*400+5,5),label,fill='black')
sheet.save(OUT/'sunset-regression.jpg',quality=95)
