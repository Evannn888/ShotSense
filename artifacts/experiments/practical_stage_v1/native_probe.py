"""Native output parity, delivery timing and fixed crops; no photographic retuning."""
import hashlib, importlib.util, json, time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from src.lut_natural import process_jpeg
from src.local_tone import local_shadow_lift
from src.photo_delivery import PhotoDelivery
from src.photo_engine import encode_png
from artifacts.experiments.practical_stage_v1.prepare_fresh import HERE,ROOT,DATA

def sha(data):return hashlib.sha256(data).hexdigest()
def timed(fn):
 start=time.perf_counter();value=fn();return value,time.perf_counter()-start

def main():
 torch.set_num_threads(1)
 inputs=json.loads((HERE/'fresh_inputs.json').read_text())
 fixed=[(i['id'],ROOT/i['original'],i['original_sha256']) for i in inputs]
 old=Path('/Users/evanchen/Downloads/ahmet-yuksek-7lK0bpUj8AA-unsplash.jpg')
 fixed.append(('old-50mp',old,'2fc5b672331cfb4e4556522c5dc8a7e871200a612012936c9a73be9e24558ff3'))
 contract=HERE/'native_inputs.json';assert not contract.exists()
 contract.write_text(json.dumps([{'id':i,'path':str(p),'sha256':h} for i,p,h in fixed],indent=2)+'\n')
 spec=importlib.util.spec_from_file_location('old_photo_engine',HERE/'before/src/photo_engine.py')
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
 rows=[];out=DATA/'native';out.mkdir(exist_ok=False)
 for name,path,digest in fixed:
  assert sha(path.read_bytes())==digest
  (payload,pixels),inference_seconds=timed(lambda:process_jpeg(path))
  folder=out/name;folder.mkdir()
  row={'id':name,'input_sha256':digest,'size':[pixels['original'].shape[1],pixels['original'].shape[0]],'inference_seconds':inference_seconds}
  if name=='old-50mp':
   (old_before,old_after,old_meta),old_seconds=timed(lambda:module.render_photo(pixels,1.))
   delivery,new_seconds=timed(lambda:PhotoDelivery(pixels))
   overview,overview_seconds=timed(delivery.overview)
   times=[timed(delivery.overview)[1] for _ in range(5)]
   png,png_seconds=timed(delivery.png);jpeg,jpeg_seconds=timed(delivery.jpeg)
   assert png==old_after and delivery.metadata['size']==old_meta['size']
   export=folder/'native.jpg';export.write_bytes(jpeg)
   with Image.open(export) as im:assert list(im.size)==row['size'] and im.info['icc_profile']
   zero=PhotoDelivery(pixels,0);assert zero.png()==old_before
   row['delivery']={'old_full_render_seconds':old_seconds,'native_blend_seconds':new_seconds,
    'overview_seconds':overview_seconds,'cached_overview_median_seconds':float(np.median(times)),
    'explicit_png_seconds':png_seconds,'explicit_jpeg_seconds':jpeg_seconds,
    'old_browser_image_bytes':len(old_before)+len(old_after),'new_browser_image_bytes':sum(map(len,overview)),
    'native_png_bytes':len(png),'native_jpeg_bytes':len(jpeg),'exact_before_png':True,'exact_adjusted_png':True,
    'output_png_sha256':sha(png),'output_jpeg_sha256':sha(jpeg)}
   del old_before,old_after,png,jpeg,delivery,zero
  scene,sp=process_jpeg(path,scene_aware=True)
  spatial_meta,spatial=local_shadow_lift(sp['natural_base'],sp['original'],scene['shadow_adjustment']['strength'])
  assert np.all(spatial>=sp['natural_base']) and np.all(spatial<=sp['adjusted'])
  h,w=pixels['original'].shape[:2]
  # Fixed geometric positions; not selected after inspecting candidate output.
  points=[(.5,.45),(.5,.8),(.15,.5)]
  canvas=Image.new('RGB',(1320,350*len(points)),'#f4f4f4');draw=ImageDraw.Draw(canvas)
  views={'decoded':pixels['original'],'default':pixels['adjusted'],'scene':sp['adjusted'],'spatial':spatial}
  crop_records=[]
  for n,(cx,cy) in enumerate(points):
   x=max(0,min(w-320,round(cx*w)-160));y=max(0,min(h-320,round(cy*h)-160))
   crop_records.append([x,y,x+320,y+320])
   for col,(label,view) in enumerate(views.items()):
    crop=view[y:y+320,x:x+320];file=folder/f'{n}-{label}.png';file.write_bytes(encode_png(crop))
    canvas.paste(Image.fromarray(crop),(col*330,n*350+25));draw.text((col*330,n*350+3),label,fill='#111',font=font)
  canvas.save(folder/'native-crops.jpg',quality=96)
  row.update(crops=crop_records,spatial=spatial_meta)
  rows.append(row);(HERE/'native_results.json').write_text(json.dumps(rows,indent=2)+'\n')
  print(name,row['size'],round(inference_seconds,2),'s',flush=True)
if __name__=='__main__':main()
