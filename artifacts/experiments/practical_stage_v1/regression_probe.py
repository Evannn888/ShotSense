"""Fixed user-reviewed old counterexamples; regression evidence, not acceptance."""
import hashlib,importlib.util,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from src.lut_natural import process_jpeg
from src.local_tone import local_shadow_lift
from src.photo_engine import encode_png
from artifacts.experiments.practical_stage_v1.prepare_fresh import HERE,ROOT,DATA

torch.set_num_threads(1)
names=['a0341-dgw_002','a3322-_dgw6269','a2654-img_0032','a4796-20090208_at_17h53m27__mg_0089']
paths=[ROOT/'data/external/fivek_current_effect_v1/input_jpeg'/(n+'.jpg') for n in names]
freeze=HERE/'regression_inputs.json';assert not freeze.exists()
freeze.write_text(json.dumps([{'id':n,'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for n,p in zip(names,paths)],indent=2)+'\n')
spec=importlib.util.spec_from_file_location('old_lut_natural',HERE/'before/src/lut_natural.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
canvas=Image.new('RGB',(1360,330*len(names)),'#f4f4f4');draw=ImageDraw.Draw(canvas);rows=[]
out=DATA/'regressions';out.mkdir(exist_ok=False)
for n,(name,path) in enumerate(zip(names,paths)):
 default,pixels=process_jpeg(path);_,prior=old.process_jpeg(path)
 assert np.array_equal(pixels['original'],prior['original']) and np.array_equal(pixels['adjusted'],prior['adjusted'])
 scene,sp=process_jpeg(path,scene_aware=True)
 meta,spatial=local_shadow_lift(sp['natural_base'],sp['original'],scene['shadow_adjustment']['strength'])
 assert np.all(spatial>=sp['natural_base']) and np.all(spatial<=sp['adjusted'])
 draw.text((10,n*330+3),name,fill='#111',font=font);exports={}
 for col,(label,rgb) in enumerate({'decoded':pixels['original'],'default':pixels['adjusted'],'scene':sp['adjusted'],'spatial':spatial}.items()):
  image=Image.fromarray(rgb);image.thumbnail((328,278),Image.Resampling.LANCZOS)
  canvas.paste(image,(col*340+(340-image.width)//2,n*330+26+(278-image.height)//2))
  draw.text((col*340+10,n*330+308),label,fill='#111',font=font)
  export=out/(name+'-'+label+'.png');export.write_bytes(encode_png(rgb))
  exports[label]={'path':str(export.relative_to(ROOT)),'sha256':hashlib.sha256(export.read_bytes()).hexdigest()}
 rows.append({'id':name,'default_exact_before_stage':True,'spatial_exact_scene':bool(np.array_equal(spatial,sp['adjusted'])),'spatial':meta,'exports':exports})
canvas.save(out/'fixed-counterexamples.jpg',quality=95)
(HERE/'regression_results.json').write_text(json.dumps(rows,indent=2)+'\n')
print('Four old counterexamples preserve exact default baseline',flush=True)
