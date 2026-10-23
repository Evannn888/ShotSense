"""Native styles from fixed unretouched-RAW base, exact v1 recipes; no tuning."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'

from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V1 = HERE.with_name('style_lut_comparison_v1')
sys.path[:0] = [str(ROOT), str(V1)]

import concurrent.futures
import hashlib
import io
import json
import shutil
import time
import traceback
import numpy as np
from PIL import Image
from src.photo_input import decode_photo
from src.photo_engine import encode_png
from src.film_style import analyze_style, compose
from lut_engine import load_hald_png, apply_hald_uint8
from render_comparison import (routes, family_routes, FAMILIES, ICC, sha,
                               pixel_sha, counters, make_sheet, write_json)


def verify_freeze():
    frozen = json.loads((HERE/'freeze.json').read_text())
    for name, digest in frozen['files'].items():
        if sha(ROOT/name) != digest:
            raise RuntimeError('Frozen file changed: ' + name)
    return frozen


def render_photo(row):
    import cv2
    cv2.setNumThreads(1)
    pid = row['id']; src = ROOT/row['path']
    if row['split'] != 'train':
        raise ValueError('Source is not authorized development: '+pid)
    if sha(src) != row['sha256']:
        raise RuntimeError('Source changed: '+pid)
    out = HERE/'results'/pid
    out.mkdir(parents=True, exist_ok=True)
    record_file = out/'record.json'
    if record_file.exists():
        saved = json.loads(record_file.read_text())
        for item in saved['outputs']:
            if sha(HERE/item['native_path']) != item['file_sha256']:
                raise RuntimeError('Saved native changed: '+pid)
        print('REUSE', pid, flush=True)
        return saved
    assets = json.loads((HERE/'assets/manifest.json').read_text())
    luts = {a['id']: load_hald_png(HERE/'assets'/a['local_path'], metadata=a)
            for a in assets['assets']}
    original, profile = decode_photo(src)
    source_hash = pixel_sha(original); h,w = original.shape[:2]
    if min(w,h) < 512:
        raise ValueError('Native crop requires >=512px: '+pid)
    cx,cy = row['roi_center']
    left = max(0,min(w-512,round(w*cx)-256))
    top = max(0,min(h-512,round(h*cy)-256))
    cropbox = [left,top,left+512,top+512]
    rec = {'id':pid, 'category':row['category'], 'source_path':row['path'],
           'source_sha256':row['sha256'], 'decoded_pixel_sha256':source_hash,
           'size':[w,h], 'icc_converted':profile, 'roi_box':cropbox,
           'roi_reason':row['roi_reason'], 'outputs':[],
           'reused_development':True, 'v1_byte_reuse':False,
           'raw_path':row['raw_path'], 'raw_sha256':row['raw_sha256'],
           'source_kind':'raw_baseline'}
    began = time.perf_counter()
    for route in routes():
        start = time.perf_counter()
        if route == 'original':
            pixels = original.copy(); meta = {'type':'source'}
        elif route.startswith('old_'):
            preset = route[len('old_'):-len('_70')]
            plan = analyze_style(original, preset)
            meta,pixels = compose(original,plan,style_strength=.7,technical_strength=0.)
            _,zero = compose(original,plan,style_strength=0.,technical_strength=0.)
            assert np.array_equal(zero,original)
            del zero
        else:
            aid,dose = route.rsplit('_',1)
            zero = apply_hald_uint8(original,luts[aid],amount=0.)
            assert np.array_equal(zero,original)
            del zero
            pixels = apply_hald_uint8(original,luts[aid],amount=int(dose)/100)
            meta = {'asset':aid,'strength':int(dose)/100,'technical_strength':0.,
                    'interpolation':'trilinear','domain':'encoded sRGB assumed from author collection',
                    'faithful_endpoint':'no hidden endpoint or skin restoration'}
        elapsed = time.perf_counter()-start
        assert pixels.dtype == np.uint8 and pixels.shape == original.shape
        endpoint = counters(original,pixels)
        data = encode_png(pixels); native = out/(route+'.png'); native.write_bytes(data)
        with Image.open(io.BytesIO(data)) as decoded:
            assert decoded.info.get('srgb') == 0
            assert decoded.mode == 'RGB' and decoded.size == (w,h)
            assert np.array_equal(np.asarray(decoded),pixels)
        preview = Image.fromarray(pixels)
        preview.thumbnail((1280,1280),Image.Resampling.LANCZOS)
        preview_path = out/(route+'.preview.jpg')
        preview.save(preview_path,quality=95,subsampling=0,icc_profile=ICC)
        crop_path = out/(route+'.crop.png')
        crop_path.write_bytes(encode_png(pixels[top:top+512,left:left+512]))
        rec['outputs'].append({'route':route,'native_path':str(native.relative_to(HERE)),
            'preview_path':str(preview_path.relative_to(HERE)),
            'crop_path':str(crop_path.relative_to(HERE)), 'file_sha256':sha(native),
            'pixel_sha256':pixel_sha(pixels),'native_dimensions_verified':True,
            'png_exact_roundtrip':True,'srgb_marker':True,
            'render_seconds_including_identity_probe':elapsed,
            'endpoint_counts':endpoint,'metadata':meta})
        del pixels,data,preview
    byroute = {item['route']:item for item in rec['outputs']}
    rec['sheets'] = {}
    for family in FAMILIES:
        keys = family_routes(family)
        overview = out/(family+'.sheet.jpg'); detail = out/(family+'.detail.jpg')
        make_sheet([(k,HERE/byroute[k]['preview_path']) for k in keys],overview,
                   title=pid+' | '+family+' | full-frame overview')
        make_sheet([(k,HERE/byroute[k]['crop_path']) for k in keys],detail,crops=True,
                   title=pid+' | '+family+' | native 512px crop')
        rec['sheets'][family] = {'overview':str(overview.relative_to(HERE)),
                                  'detail':str(detail.relative_to(HERE))}
    assert sha(src) == row['sha256'] and pixel_sha(original) == source_hash
    rec['render_seconds'] = time.perf_counter()-began
    write_json(record_file,rec)
    print('DONE',pid,w,h,round(rec['render_seconds'],1),'seconds',flush=True)
    return rec


def run():
    verify_freeze()
    candidates = json.loads((HERE/'source_candidates.json').read_text())
    photos = candidates['photos']
    began = time.perf_counter()
    records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(render_photo,row):row['id'] for row in photos}
        for job in concurrent.futures.as_completed(jobs):
            records.append(job.result())
            print('PROGRESS',len(records),'/',len(photos),flush=True)
    order = {row['id']:i for i,row in enumerate(photos)}
    records.sort(key=lambda r:order[r['id']])
    verify_freeze()
    receipt = {'status':'native_render_complete_visual_review_pending',
        'scope':'24 reused training-intersection RAWs, fixed base development; no independent test acceptance',
        'freeze_sha256':sha(HERE/'freeze.json'),'photos':records,
        'photo_count':len(records),'native_output_count':sum(len(r['outputs']) for r in records),
        'elapsed_seconds':time.perf_counter()-began,'all_frozen_files_unchanged':True,
        'v1_byte_reuse_photo_count':sum(bool(r.get('v1_byte_reuse')) for r in records)}
    write_json(HERE/'run_receipt.json',receipt)
    print('COMPLETE',receipt['photo_count'],receipt['native_output_count'],flush=True)


if __name__ == '__main__':
    try:
        run()
    except Exception:
        failure = HERE/'attempt_failures'; failure.mkdir(exist_ok=True)
        write_json(failure/(str(time.time_ns())+'.json'),
                   {'traceback':traceback.format_exc(),'outputs_retained':True})
        raise
