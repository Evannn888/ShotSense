"""Follow server standard-thumbnail guidance; never retry blocked originals."""
import hashlib,json,urllib.parse,urllib.request
from pathlib import Path
from PIL import Image,ImageCms
from src.photo_input import decode_photo
from artifacts.experiments.practical_stage_v1.prepare_fresh import HERE,ROOT,DATA

def main():
 assert not (HERE/'evaluation_inputs.json').exists(),'Preserve completed preparation'
 selected=json.loads((HERE/'fresh_selection.json').read_text())
 originals=json.loads((HERE/'fresh_inputs.json').read_text());done={i['id'] for i in originals}
 items=[];failures=[]
 pages={}
 for width in (960,500):
  group=[i for i in selected if i['id'] not in done and (i['page']['imageinfo'][0]['width']>=960)==(width==960)]
  if not group:continue
  q={'action':'query','format':'json','prop':'imageinfo|revisions','titles':'|'.join('File:'+i['title'] for i in group),'iiprop':'url|size|sha1|extmetadata','iiurlwidth':width,'rvprop':'ids|timestamp'}
  url='https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(q)
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'ShotSenseLocalResearch/1.0'}),timeout=30) as r:data=r.read(8*1024*1024)
  (HERE/f'commons_previews_{width}.json').write_bytes(data)
  pages.update({p['title']:p for p in json.loads(data)['query']['pages'].values()})
 icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
 for item in selected:
  if item['id'] in done:continue
  try:
   info=pages['File:'+item['title']]['imageinfo'][0];url=info['thumburl']
   assert url!=info['url'],'Do not retry original URL'
   source=DATA/(item['id']+'.published.jpg')
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'ShotSenseLocalResearch/1.0'}),timeout=30) as r:data=r.read(16*1024*1024+1)
   assert 0<len(data)<=16*1024*1024
   source.write_bytes(data);rgb,profile=decode_photo(source)
   assert [rgb.shape[1],rgb.shape[0]]==[info['thumbwidth'],info['thumbheight']]
   image=Image.fromarray(rgb);image.thumbnail((960,960),Image.Resampling.LANCZOS)
   diagnostic=DATA/(item['id']+'.diagnostic.jpg');image.save(diagnostic,quality=100,subsampling=0,icc_profile=icc)
   ext=item['page']['imageinfo'][0]['extmetadata']
   from artifacts.experiments.practical_stage_v1.prepare_fresh import plain
   original_info=item['page']['imageinfo'][0]
   items.append({k:item[k] for k in ('id','category','split','title')}|{'original':str(source.relative_to(ROOT)),'original_sha256':hashlib.sha256(data).hexdigest(),'diagnostic':str(diagnostic.relative_to(ROOT)),'diagnostic_sha256':hashlib.sha256(diagnostic.read_bytes()).hexdigest(),'original_size':[rgb.shape[1],rgb.shape[0]],'commons_original_size':[original_info['width'],original_info['height']],'diagnostic_size':list(image.size),'author':plain(original_info,'Artist'),'license':plain(original_info,'LicenseShortName'),'license_url':plain(original_info,'LicenseUrl'),'source_url':info['descriptionurl'],'commons_revision':pages['File:'+item['title']]['revisions'][0],'original_sha1_verified':False,'downloaded_asset_type':'published_standard_preview','published_preview_url':url})
   print('Prepared published preview',item['id'],rgb.shape[:2],flush=True)
  except Exception as e:
   failures.append({'id':item['id'],'title':item['title'],'error':str(e),'http_status':getattr(e,'code',None),'retry_after':getattr(e,'headers',{}).get('Retry-After')})
   print('Preview unavailable',item['id'],str(e),flush=True)
  (HERE/'fresh_preview_inputs.json').write_text(json.dumps(items,indent=2,ensure_ascii=False)+'\n')
  (HERE/'fresh_preview_unavailable.json').write_text(json.dumps(failures,indent=2)+'\n')
 all_items=originals+items
 (HERE/'evaluation_inputs.json').write_text(json.dumps(sorted(all_items,key=lambda i:i['id']),indent=2,ensure_ascii=False)+'\n')
 print('Evaluation sources',len(all_items),'originals',len(originals),'published previews',len(items),'missing',len(failures),flush=True)
if __name__=='__main__':main()
