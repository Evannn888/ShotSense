"""Frozen native-size development-only comparison; no production mutation."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import hashlib
import json
import time
import traceback
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageCms

from src.photo_input import decode_photo
from src.photo_engine import encode_png
from src.film_style import analyze_style, compose, PRESETS
from lut_engine import load_hald_png, apply_hald_uint8

FAMILIES = {
    'warm': ('warm_film', 'kodak_portra_160', 'kodak_portra_400'),
    'clean': ('clean_film', 'fuji_400h', 'fuji_superia_reala_100'),
    'cinema': ('teal_orange', 'kodak_kodachrome_64', 'fuji_provia_100f'),
}
ROIS = {
    'portrait_skin-06': (.53, .36, 'face/skin in daylight'),
    'portrait_skin-07': (.50, .39, 'studio face/skin'),
    'indoor_mixedlight-28830218': (.43, .40, 'face in intentional mixed blue/orange light'),
    'indoor_mixedlight-32608379': (.51, .55, 'window, coffee machine and porcelain'),
    'backlight_highcontrast-10352672': (.48, .32, 'sunrays and dark tree edges'),
    'backlight_highcontrast-33661761': (.54, .45, 'backlit hair and face'),
    'landscape_flatlight-28787309': (.50, .35, 'cloud and rock'),
    'landscape_flatlight-34988840': (.50, .55, 'tree and cloud boundary'),
    'sunset_warmintent-27823667': (.50, .67, 'children and sunlit road'),
    'sunset_warmintent-37575352': (.60, .72, 'crowd faces in warm light'),
    'night_dimintent-11866546': (.39, .55, 'dark car and wet reflections'),
    'night_dimintent-12944863': (.45, .70, 'bike, street and night lights'),
}
ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def pixel_sha(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def counters(source, output):
    values = dict(new_black_pixels=0, new_full_pixels=0, new_zero_channels=0,
                  new_full_channels=0, changed_pixels=0)
    for y in range(0, len(source), 128):
        a,b = source[y:y+128], output[y:y+128]
        values['new_black_pixels'] += int((np.all(b==0,axis=-1)&~np.all(a==0,axis=-1)).sum())
        values['new_full_pixels'] += int((np.any(b==255,axis=-1)&~np.any(a==255,axis=-1)).sum())
        values['new_zero_channels'] += int(((b==0)&(a!=0)).sum())
        values['new_full_channels'] += int(((b==255)&(a!=255)).sum())
        values['changed_pixels'] += int(np.any(a!=b,axis=-1).sum())
    values['pixel_count'] = int(source.shape[0]*source.shape[1])
    return values


def routes():
    return ['original'] + ['old_'+p+'_70' for p in PRESETS] + [
        a+'_'+str(s) for a in ('kodak_portra_160','kodak_portra_400','fuji_400h',
          'fuji_superia_reala_100','kodak_kodachrome_64','fuji_provia_100f') for s in (70,100)]


def family_routes(family):
    old,a,b = FAMILIES[family]
    return ['original','old_'+old+'_70', a+'_70',a+'_100',b+'_70',b+'_100']


def make_sheet(items, out, *, crops=False, title=''):
    width, cell_h = 600, (558 if not crops else 558)
    sheet=Image.new('RGB',(width*3,cell_h*2+42),(245,245,242))
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    draw.text((12,12),title,fill='black',font=font)
    for i,(label,path) in enumerate(items):
        x,y=(i%3)*width,(i//3)*cell_h+42
        with Image.open(path) as im:
            im=im.convert('RGB'); im.thumbnail((580,512),Image.Resampling.LANCZOS)
            sheet.paste(im,(x+(width-im.width)//2,y+34+(512-im.height)//2))
        draw.text((x+10,y+8),label,fill='black',font=font)
    sheet.save(out,quality=95,subsampling=0,icc_profile=ICC)


def run():
    freeze=json.loads((HERE/'freeze.json').read_text())
    for name,digest in freeze['files'].items():
        if sha(ROOT/name)!=digest: raise RuntimeError('Frozen file changed: '+name)
    candidates=json.loads((HERE/'source_candidates.json').read_text())
    assets=json.loads((HERE/'assets/manifest.json').read_text())
    luts={a['id']:load_hald_png(HERE/'assets'/a['local_path'],metadata=a) for a in assets['assets']}
    if len(candidates['photos'])!=12 or len(luts)!=6: raise ValueError('Unexpected frozen counts')
    records=[]; began=time.perf_counter()
    for row in candidates['photos']:
        pid=row['id']; src=ROOT/row['path']
        if row['split']!='development' or pid not in ROIS:raise ValueError('Not approved development')
        if sha(src)!=row['sha256']:raise RuntimeError('Source hash changed')
        out=HERE/'results'/pid
        out.mkdir(parents=True,exist_ok=True)
        record_file=out/'record.json'
        if record_file.exists():
            saved=json.loads(record_file.read_text())
            for r in saved['outputs']:
                if sha(HERE/r['native_path'])!=r['file_sha256']:raise RuntimeError('Existing native changed')
            records.append(saved); print('REUSE',pid,flush=True); continue
        original,profile=decode_photo(src)
        source_hash=pixel_sha(original); h,w=original.shape[:2]
        cx,cy,roi_label=ROIS[pid]
        left=max(0,min(w-512,round(w*cx)-256)); top=max(0,min(h-512,round(h*cy)-256))
        cropbox=(left,top,min(w,left+512),min(h,top+512))
        rec={'id':pid,'category':row['category'],'source_path':row['path'],
             'source_sha256':row['sha256'],'decoded_pixel_sha256':source_hash,
             'size':[w,h],'icc_converted':profile,'roi_box':cropbox,'roi_reason':roi_label,
             'outputs':[],'reused_development':True}
        for route in routes():
            start=time.perf_counter()
            if route=='original': pixels=original.copy(); meta={'type':'source'}
            elif route.startswith('old_'):
                preset=route[len('old_'):-len('_70')]
                meta,pixels=compose(original,analyze_style(original,preset),style_strength=.7,technical_strength=0.)
                _,zero=compose(original,analyze_style(original,preset),style_strength=0.,technical_strength=0.)
                assert np.array_equal(zero,original)
                del zero
            else:
                aid,dose=route.rsplit('_',1)
                zero=apply_hald_uint8(original,luts[aid],amount=0.)
                assert np.array_equal(zero,original)
                del zero
                pixels=apply_hald_uint8(original,luts[aid],amount=int(dose)/100)
                meta={'asset':aid,'strength':int(dose)/100,'technical_strength':0.,'interpolation':'trilinear',
                      'domain':'encoded sRGB assumed from author collection; no additional correction',
                      'faithful_endpoint':'no hidden black/white guard or skin adaptation'}
            render_seconds=time.perf_counter()-start
            assert pixels.dtype==np.uint8 and pixels.shape==original.shape
            endpoint=counters(original,pixels)
            data=encode_png(pixels); native=out/(route+'.png'); native.write_bytes(data)
            with Image.open(io.BytesIO(data)) as decoded:
                assert decoded.info.get('srgb')==0
                assert decoded.mode=='RGB' and decoded.size==(w,h)
                assert np.array_equal(np.asarray(decoded),pixels)
            preview=Image.fromarray(pixels); preview.thumbnail((1280,1280),Image.Resampling.LANCZOS)
            preview_path=out/(route+'.preview.jpg')
            preview.save(preview_path,quality=95,subsampling=0,icc_profile=ICC)
            crop_path=out/(route+'.crop.png')
            crop=pixels[top:cropbox[3],left:cropbox[2]]
            crop_path.write_bytes(encode_png(crop))
            rec['outputs'].append({'route':route,'native_path':str(native.relative_to(HERE)),
                'preview_path':str(preview_path.relative_to(HERE)),'crop_path':str(crop_path.relative_to(HERE)),
                'file_sha256':hashlib.sha256(data).hexdigest(),'pixel_sha256':pixel_sha(pixels),
                'native_dimensions_verified':True,'png_exact_roundtrip':True,'srgb_marker':True,
                'render_seconds_including_identity_probe':render_seconds,'endpoint_counts':endpoint,'metadata':meta})
            del pixels,data,preview,crop
        byroute={r['route']:r for r in rec['outputs']}
        rec['sheets']={}
        for family in FAMILIES:
            keys=family_routes(family)
            path=out/(family+'.sheet.jpg'); detail=out/(family+'.detail.jpg')
            make_sheet([(k,HERE/byroute[k]['preview_path']) for k in keys],path,title=pid+' | '+family+' | full-frame overview')
            make_sheet([(k,HERE/byroute[k]['crop_path']) for k in keys],detail,crops=True,title=pid+' | '+family+' | native 512px crop')
            rec['sheets'][family]={'overview':str(path.relative_to(HERE)),'detail':str(detail.relative_to(HERE))}
        assert sha(src)==row['sha256'] and pixel_sha(original)==source_hash
        write_json(record_file,rec); records.append(rec)
        print('DONE',pid,w,h,flush=True)
        del original
    for name,digest in freeze['files'].items():assert sha(ROOT/name)==digest
    receipt={'status':'native_render_and_roundtrip_complete_visual_review_pending',
        'scope':'12 reused development photos; open-label assistant screening, not held-out/user preference',
        'freeze_sha256':sha(HERE/'freeze.json'),'photos':records,'photo_count':len(records),
        'native_output_count':sum(len(r['outputs']) for r in records),
        'elapsed_seconds':time.perf_counter()-began,'all_frozen_files_unchanged':True}
    write_json(HERE/'run_receipt.json',receipt)
    print('COMPLETE',receipt['native_output_count'],'native PNGs',flush=True)


if __name__=='__main__':
    try:run()
    except Exception:
        folder=HERE/'attempt_failures'; folder.mkdir(exist_ok=True)
        write_json(folder/(str(time.time_ns())+'.json'),{'traceback':traceback.format_exc(),'outputs_retained':True})
        raise
