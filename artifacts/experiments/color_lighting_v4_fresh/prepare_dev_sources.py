"""Create source-only development contact sheets before inference; never opens held-out bytes."""
from __future__ import annotations
import csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from src.photo_input import decode_photo
from src.photo_engine import encode_png
from evaluate_dev import MANIFEST, dev_entries, freeze_baseline


def main():
    entries=dev_entries()
    freeze_baseline(entries)
    out=HERE/'source_review'; out.mkdir(exist_ok=True)
    if (out/'source_inventory.json').exists():
        raise RuntimeError('Source-only review sheets already exist; refusing to overwrite the frozen first phase')
    manifest_sha=hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    originals=[]
    for row in entries:
        path=Path(row['_path']); raw_sha=hashlib.sha256(path.read_bytes()).hexdigest()
        rgb,profile=decode_photo(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=raw_sha: raise RuntimeError('Source changed')
        target=out/'originals'/f"{row['id']}.png"; target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(encode_png(rgb))
        originals.append({'id':row['id'],'category':row.get('category'),'split':'development',
            'source_path':str(path.relative_to(ROOT)),'source_sha256':raw_sha,
            'decoded_rgb_sha256':hashlib.sha256(memoryview(np.ascontiguousarray(rgb))).hexdigest(),
            'decoded_size':[int(rgb.shape[1]),int(rgb.shape[0])],
            'embedded_icc_converted_to_srgb':bool(profile),
            'source_sheet_path':str(target.relative_to(HERE))})
    # Two across, two down, each page exactly four images (last page may be sparse).
    cell_w,cell_h=790,500; header_h=58; page_w=1600; page_h=2*(cell_h+header_h)
    for page_start in range(0,len(originals),4):
        page=Image.new('RGB',(page_w,page_h),'white'); draw=ImageDraw.Draw(page)
        for slot,row in enumerate(originals[page_start:page_start+4]):
            x=(slot%2)*800; y=(slot//2)*(cell_h+header_h)
            draw.text((x+10,y+8),f"{row['id']}  |  {row['category'] or 'uncategorized'}",fill='black')
            with Image.open(HERE/row['source_sheet_path']) as image:
                image=image.convert('RGB'); image.thumbnail((cell_w,cell_h),Image.Resampling.LANCZOS)
                page.paste(image,(x+(800-image.width)//2,y+header_h+(cell_h-image.height)//2))
        page.save(out/f'originals-{page_start//4+1:02d}.jpg',quality=93,subsampling=0)
    (out/'source_inventory.json').write_text(json.dumps({'scope':'development originals only; no inference performed',
        'manifest_sha256':manifest_sha,'count':len(originals),'sources':originals,
        'contact_sheets':[f'originals-{i:02d}.jpg' for i in range(1,(len(originals)+3)//4+1)],
        'created_unix':time.time()},indent=2,sort_keys=True)+'\n')
    with (out/'parent_review_template.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['photo_id','category','original_assessment','reviewer','confidence','notes'])
        for row in originals:w.writerow([row['id'],row['category'],'','','',''])
    print(json.dumps({'count':len(originals),'contact_sheets':(len(originals)+3)//4,
        'source_inventory':str((out/'source_inventory.json').relative_to(HERE)),
        'review_template':str((out/'parent_review_template.csv').relative_to(HERE))},indent=2))

if __name__=='__main__': main()
