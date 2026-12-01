import sys,json,hashlib,urllib.request,urllib.parse,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).parent
OUT=ROOT/'data/user_photo_diagnostics/quality-stage-v2/second';OUT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    selected_path=HERE/'second_selection.json'
    if not selected_path.exists():
        old='\n'.join(p.read_text(errors='replace') for p in (ROOT/'artifacts/experiments').glob('*/fresh*inputs.json'))
        old+='\n'+(ROOT/'artifacts/experiments/practical_stage_v1/fresh_selection.json').read_text()
        old+='\n'+(HERE/'fresh_selection.json').read_text()
        selected=[]
        search=json.loads((ROOT/'artifacts/experiments/practical_stage_v1/fresh_search_metadata.json').read_text())
        for category,q in search.items():
            pages=list(q['response']['query']['pages'].values())
            eligible=[]
            for p in pages:
                i=p.get('imageinfo',[{}])[0]
                if i.get('mime')=='image/jpeg' and i['width']>=400 and i['height']>=300 and i['width']*i['height']<=64_000_000 and i['sha1'] not in old and p['title'] not in old:
                    eligible.append(p)
            for n,p in enumerate(sorted(eligible,key=lambda p:p['imageinfo'][0]['sha1'])[:2]):selected.append(dict(id=f'second-{category}-{n+1}',category=category,page=p))
        selected_path.write_text(json.dumps(selected,indent=2))
        files=['../../../src/automatic_color.py'];(HERE/'frozen_second.json').write_text(json.dumps({f:sha(HERE/f) for f in files},indent=2))
    selected=json.loads(selected_path.read_text());records=[]
    for item in selected:
        dest=OUT/(item['id']+'.jpg')
        try:
            if not dest.exists():
                query={'action':'query','format':'json','prop':'imageinfo','titles':item['page']['title'],'iiprop':'url|size|sha1|extmetadata','iiurlwidth':960}
                url='https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(query)
                req=urllib.request.Request(url,headers={'User-Agent':'ShotSenseLocalResearch/1.0'})
                with urllib.request.urlopen(req,timeout=30) as response:metadata=json.load(response)
                (OUT/(item['id']+'-metadata.json')).write_text(json.dumps(metadata,indent=2))
                info=next(iter(metadata['query']['pages'].values()))['imageinfo'][0]
                req=urllib.request.Request(info.get('thumburl',info['url']),headers={'User-Agent':'ShotSenseLocalResearch/1.0'})
                with urllib.request.urlopen(req,timeout=30) as response:blob=response.read(32*1024*1024)
                dest.write_bytes(blob)
            records.append(dict(id=item['id'],path=str(dest.relative_to(ROOT)),sha256=sha(dest),status='downloaded'))
        except Exception as e:records.append(dict(id=item['id'],status='unavailable',error=str(e)))
        print(records[-1],flush=True)
    (HERE/'second_inputs.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main()
