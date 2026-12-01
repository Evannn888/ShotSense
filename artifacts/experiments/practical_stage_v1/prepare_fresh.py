"""Metadata-selected fresh diagnostic sources, frozen before downloads/inference."""
import hashlib,html,json,re,urllib.request
from pathlib import Path
from PIL import Image,ImageCms
from src.photo_input import decode_photo

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=ROOT/'data/user_photo_diagnostics/practical-stage-v1'
SELECTED={
 'people':['Portrait of Adolescence (Unsplash).jpg','Outdoor portrait (Unsplash).jpg','Brunette woman portrait (Unsplash).jpg','Gray-haired man portrait (Unsplash).jpg','Portrait of elderly woman (Unsplash).jpg'],
 'indoor':["Caesar's restaurant interior 2019.jpg",'Interior McDonald\'s Restaurant downtown Saint Johnsbury September 2017.jpg','Interior of restaurant in Chicago, 1998.jpg','Interior of Bucci Restaurant, Brisbane.jpg','St. Lawrence restaurant interior dining area view.jpg'],
 'backlight':['Bird Of Paradise Flower Backlit Ooty Oct22 A7C 04689.jpg','Taro leaf underside, backlit by sun - edit.jpg','Backlit ficus elastica leaf texture 2014 02.jpg','Backlit mushroom.jpg','Backlit Margarita Island Sunset in Las Guevaras, Venezuela CaptureNX2.jpg'],
 'night':['New York City at night HDR.jpg','Liverpool Street station and City towers at night from Exchange Square, London.jpg','Sea Containers House from Carmelite Street at night, City of London, December 2023.jpg','Bui Vien Street, Ho Chi Minh City, at night, 2023 (13).jpg','Bike on a snowy street in Quebec City at night.jpg'],
 'sunset':['Corcovado sunset silhouette.jpg','Sunset Silhouette in Ikeja, Lagos State-Nigeria.jpg','Desert sunset silhouette (6355566809).jpg','Kitesurfer at sunset, Workum, may 2017.jpg','Orange Indonesian sunset.jpg'],
 'landscape':['Cloudy mountains (2016) 1.jpg','Beautiful green landscape covered with cloudy mountain.jpg','Looking across sugarcane fields towards cloudy mountains, Little Mulgrave, 2018.jpg','Short mountains by road during fall.jpg','Cloudy Mountain in Khudabad (20162179432).jpg']}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def plain(info,key):return html.unescape(re.sub('<[^>]+>','',info.get('extmetadata',{}).get(key,{}).get('value','')))
def main():
 assert not (HERE/'fresh_selection.json').exists(),'Preserve frozen selection'
 pages={}
 for filename in ('fresh_search_metadata.json','fresh_search_refinement.json'):
  for q in json.loads((HERE/filename).read_text()).values():
   pages.update({p['title']:p for p in q['response'].get('query',{}).get('pages',{}).values()})
 selected=[]
 for category,titles in SELECTED.items():
  for i,title in enumerate(titles):
   page=pages['File:'+title];info=page['imageinfo'][0]
   assert info['mime']=='image/jpeg' and info['width']*info['height']<=64_000_000
   assert plain(info,'Artist') and plain(info,'LicenseShortName')
   selected.append({'id':category+'-'+str(i+1),'category':category,'split':'development' if i<3 else 'held-out','title':title,'page':page})
 assert len({r['page']['imageinfo'][0]['sha1'] for r in selected})==30
 prior_titles=set()
 for path in (ROOT/'artifacts/experiments').glob('*/commons_metadata.json'):
  if path.parent==HERE:continue
  doc=json.loads(path.read_text())
  prior_titles.update(p['title'] for p in doc.get('query',{}).get('pages',{}).values())
 assert not any('File:'+r['title'] in prior_titles for r in selected),'Previously selected source'
 (HERE/'fresh_selection.json').write_text(json.dumps(selected,indent=2,ensure_ascii=False)+'\n')
 DATA.mkdir(exist_ok=False)
 icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
 prepared=[];failures=[]
 for item in selected:
  info=item['page']['imageinfo'][0];source=DATA/(item['id']+'.jpg')
  try:
   req=urllib.request.Request(info['url'],headers={'User-Agent':'ShotSenseLocalResearch/1.0'})
   with urllib.request.urlopen(req,timeout=30) as r:data=r.read(32*1024*1024+1)
   assert len(data)==info['size'] and hashlib.sha1(data).hexdigest()==info['sha1']
   source.write_bytes(data);rgb,profile=decode_photo(source)
   image=Image.fromarray(rgb);image.thumbnail((960,960),Image.Resampling.LANCZOS)
   diagnostic=DATA/(item['id']+'.diagnostic.jpg');image.save(diagnostic,quality=100,subsampling=0,icc_profile=icc)
   prepared.append({k:item[k] for k in ('id','category','split','title')}|{'original':str(source.relative_to(ROOT)),'original_sha256':sha(source),'diagnostic':str(diagnostic.relative_to(ROOT)),'diagnostic_sha256':sha(diagnostic),'original_size':[rgb.shape[1],rgb.shape[0]],'diagnostic_size':list(image.size),'author':plain(info,'Artist'),'license':plain(info,'LicenseShortName'),'license_url':plain(info,'LicenseUrl'),'source_url':info['descriptionurl'],'commons_revision':item['page']['revisions'][0],'original_sha1_verified':True})
   print('Prepared',item['id'],rgb.shape[:2],flush=True)
  except Exception as e:
   failures.append({'id':item['id'],'title':item['title'],'split':item['split'],'error':str(e),'http_status':getattr(e,'code',None),'retry_after':getattr(e,'headers',{}).get('Retry-After')})
   print('Unavailable',item['id'],str(e),flush=True)
  (HERE/'fresh_inputs.json').write_text(json.dumps(prepared,indent=2,ensure_ascii=False)+'\n')
  (HERE/'fresh_unavailable.json').write_text(json.dumps(failures,indent=2)+'\n')
 print('Prepared',len(prepared),'unavailable',len(failures),flush=True)
if __name__=='__main__':main()
