"""Frozen actual-output comparison; development before a single held-out pass."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from src.lut_natural import process_jpeg,LUMA
from src.local_tone import local_shadow_lift
from src.photo_engine import encode_png
from artifacts.experiments.practical_stage_v1.prepare_fresh import HERE,ROOT,DATA

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main(split):
 torch.set_num_threads(1)
 snapshot=HERE/'evaluation_implementation.json'
 files=['src/lut_natural.py','src/local_tone.py','src/photo_input.py','src/scene_policy.py','src/adaptive_lut.py']
 identities={p:sha(ROOT/p) for p in files}
 if snapshot.exists():assert json.loads(snapshot.read_text())==identities
 else:snapshot.write_text(json.dumps(identities,indent=2)+'\n')
 result_path=HERE/(split+'_results.json');assert not result_path.exists(),'Preserve evaluated split'
 if split=='held-out':assert (HERE/'development_visual_review.json').exists(),'Review frozen development first'
 inputs=[i for i in json.loads((HERE/'evaluation_inputs.json').read_text()) if i['split']==split]
 out=DATA/'evaluation';out.mkdir(exist_ok=True)
 records=[]
 for item in inputs:
  started=time.perf_counter();path=ROOT/item['diagnostic']
  assert sha(path)==item['diagnostic_sha256'] and sha(ROOT/item['original'])==item['original_sha256']
  default,dp=process_jpeg(path)
  scene,sp=process_jpeg(path,scene_aware=True)
  spatial_meta,spatial=local_shadow_lift(sp['natural_base'],sp['original'],scene['shadow_adjustment']['strength'])
  assert np.all(spatial<=sp['adjusted']) and np.all(spatial>=sp['natural_base'])
  views={'decoded':dp['original'],'default':dp['adjusted'],'scene':sp['adjusted'],'spatial':spatial}
  folder=out/item['id'];folder.mkdir(exist_ok=False)
  exports={}
  for label,pixels in views.items():
   assert pixels.dtype==np.uint8 and pixels.shape==dp['original'].shape
   data=encode_png(pixels);export=folder/(label+'.png');export.write_bytes(data)
   exports[label]={'path':str(export.relative_to(ROOT)),'sha256':sha(export),'pixels_sha256':hashlib.sha256(pixels).hexdigest(),'mean_luminance_codes':float((pixels.astype(np.float32)@LUMA).mean()),'changed_fraction':float(np.any(pixels!=dp['original'],axis=-1).mean())}
   with Image.open(export) as im:assert im.info['srgb']==0;np.testing.assert_array_equal(np.asarray(im),pixels)
  delta=spatial.astype(np.int16)-sp['adjusted'].astype(np.int16)
  records.append({k:item[k] for k in ('id','category','split','title','original_sha1_verified')}|{'exports':exports,'default':default,'scene':scene,'spatial':spatial_meta,'changed_vs_scene_fraction':float(np.any(delta,axis=-1).mean()),'max_delta_vs_scene_codes':int(np.abs(delta).max()),'seconds':time.perf_counter()-started})
  (folder/'record.json').write_text(json.dumps(records[-1],indent=2)+'\n')
  print(split,item['id'],'changed',records[-1]['changed_vs_scene_fraction'],flush=True)
 result_path.write_text(json.dumps(records,indent=2)+'\n')
 font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',19)
 for category in sorted({i['category'] for i in records}):
  rows=[i for i in records if i['category']==category]
  canvas=Image.new('RGB',(1360,330*len(rows)),'#f4f4f4');draw=ImageDraw.Draw(canvas)
  for n,row in enumerate(rows):
   draw.text((10,n*330+5),row['id'],fill='#111',font=font)
   for col,label in enumerate(('decoded','default','scene','spatial')):
    with Image.open(ROOT/row['exports'][label]['path']) as im:
     im.thumbnail((328,278),Image.Resampling.LANCZOS)
     canvas.paste(im,(col*340+(340-im.width)//2,n*330+33+(278-im.height)//2))
    draw.text((col*340+10,n*330+307),label,fill='#111',font=font)
  canvas.save(out/(split+'-'+category+'.jpg'),quality=94)
 print('Finished',split,len(records),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['development','held-out'],required=True)
 main(p.parse_args().split)
