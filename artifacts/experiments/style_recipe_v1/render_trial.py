"""Frozen native readability/style trial; source-only policy, no RAW edits."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CORE=HERE.with_name('style_lut_comparison_v3_raw')
V1=HERE.with_name('style_lut_comparison_v1')
sys.path[:0]=[str(ROOT),str(HERE),str(V1)]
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
from src.film_style import analyze_style,compose
from technical_base import analyze_technical,apply_technical,VERSION as TECH_VERSION
from lut_engine import load_hald_png,apply_hald_uint8
from render_comparison import sha,pixel_sha,counters,write_json,make_sheet,ICC

REUSED=['original','old_warm_film_70','old_clean_film_70','old_teal_orange_70',
        'kodak_portra_400_70','fuji_400h_70']
NEW=['technical_auto','technical_balanced','technical_mood','balanced_portra400_70',
     'balanced_fuji400h_70','balanced_teal_70','auto_portra400_70']


def verify_freeze():
    d=json.loads((HERE/'freeze.json').read_text())
    for name,digest in d['files'].items():
        if sha(ROOT/name)!=digest:raise RuntimeError('Frozen file changed: '+name)


def save_output(pid,route,pixels,source,box,metadata,elapsed):
    out=HERE/'results'/pid
    native=out/(route+'.png');data=encode_png(pixels);native.write_bytes(data)
    with Image.open(io.BytesIO(data)) as decoded:
        assert decoded.info.get('srgb')==0 and decoded.mode=='RGB'
        assert decoded.size==(source.shape[1],source.shape[0])
        assert np.array_equal(np.asarray(decoded),pixels)
    preview=Image.fromarray(pixels);preview.thumbnail((1280,1280),Image.Resampling.LANCZOS)
    preview_path=out/(route+'.preview.jpg');preview.save(preview_path,quality=95,subsampling=0,icc_profile=ICC)
    crop_path=out/(route+'.crop.png');l,t,r,b=box
    crop_path.write_bytes(encode_png(pixels[t:b,l:r]))
    return {'route':route,'native_path':str(native.relative_to(HERE)),
        'preview_path':str(preview_path.relative_to(HERE)),'crop_path':str(crop_path.relative_to(HERE)),
        'file_sha256':sha(native),'pixel_sha256':pixel_sha(pixels),
        'native_dimensions_verified':True,'png_exact_roundtrip':True,'srgb_marker':True,
        'endpoint_counts':counters(source,pixels),'metadata':metadata,'render_seconds':elapsed,
        'reused_from_core':False}


def run_photo(row):
    pid=row['id'];src=ROOT/row['path'];out=HERE/'results'/pid
    if out.exists() and not (out/'record.json').is_file() and any(out.iterdir()):
        archive=HERE/'attempt_failures';archive.mkdir(exist_ok=True)
        out.rename(archive/(pid+'-partial-'+str(time.time_ns())))
    out.mkdir(exist_ok=True,parents=True)
    if sha(src)!=row['sha256']:raise RuntimeError('Base changed: '+pid)
    path=out/'record.json'
    if path.is_file():
        rec=json.loads(path.read_text())
        for r in rec['outputs']:assert sha(HERE/r['native_path'])==r['file_sha256']
        return rec
    source,profile=decode_photo(src);source_hash=pixel_sha(source)
    base_record=json.loads((CORE/'results'/pid/'record.json').read_text())
    assert source_hash==base_record['decoded_pixel_sha256']
    rec={k:base_record[k] for k in ('id','category','source_path','source_sha256',
         'decoded_pixel_sha256','size','icc_converted','roi_box','roi_reason')}
    rec.update({'raw_path':row['raw_path'],'raw_sha256':row['raw_sha256'],'outputs':[],
                'technical_version':TECH_VERSION,'source_kind':'raw_baseline'})
    for route in REUSED:
        item=next(r for r in base_record['outputs'] if r['route']==route)
        saved=dict(item)
        for field in ('native_path','preview_path','crop_path'):
            original=CORE/item[field];target=HERE/item[field]
            assert not target.exists()
            shutil.copy2(original,target)
            assert sha(original)==sha(target)
        saved['reused_from_core']=True
        rec['outputs'].append(saved)
    began=time.perf_counter();plans={};bases={}
    for mode in ('auto','balanced','mood'):
        plans[mode]=analyze_technical(source,evidence=None,mode=mode)
        zero_meta,zero=apply_technical(source,plans[mode],strength=0)
        assert np.array_equal(zero,source);del zero
        meta,pixels=apply_technical(source,plans[mode],strength=1)
        bases[mode]=pixels
        rec['outputs'].append(save_output(pid,'technical_'+mode,pixels,source,rec['roi_box'],
            {'technical':meta,'technical_plan':plans[mode],'style_strength':0.},time.perf_counter()-began))
    assets=json.loads((CORE/'assets/manifest.json').read_text())['assets']
    luts={r['id']:load_hald_png(CORE/'assets'/r['local_path'],metadata=r)
          for r in assets if r['id'] in ('kodak_portra_400','fuji_400h')}
    for route,mode,aid in [('balanced_portra400_70','balanced','kodak_portra_400'),
                           ('balanced_fuji400h_70','balanced','fuji_400h'),
                           ('auto_portra400_70','auto','kodak_portra_400')]:
        start=time.perf_counter();base=bases[mode]
        pixels=apply_hald_uint8(base,luts[aid],amount=.7)
        meta={'technical_version':TECH_VERSION,'technical_plan':plans[mode],
              'technical_strength':1.,'technical_pixel_sha256':pixel_sha(base),
              'style_strength':.7,'asset':aid,'composition':'source -> technical -> LUT blend',
              'endpoint_policy':'technical guarded; faithful LUT endpoints measured without hidden restoration'}
        rec['outputs'].append(save_output(pid,route,pixels,source,rec['roi_box'],meta,time.perf_counter()-start))
        del pixels
    start=time.perf_counter();base=bases['balanced']
    plan=analyze_style(source,'teal_orange',technical_base=base,technical_version=TECH_VERSION)
    meta,pixels=compose(source,plan,technical_base=base,technical_version=TECH_VERSION,
                         technical_strength=1.,style_strength=.7)
    _,identity=compose(source,plan,technical_base=base,technical_version=TECH_VERSION,
                         technical_strength=0.,style_strength=0.)
    assert np.array_equal(identity,source);del identity
    _,technical_only=compose(source,plan,technical_base=base,technical_version=TECH_VERSION,
                         technical_strength=1.,style_strength=0.)
    assert np.array_equal(technical_only,base);del technical_only
    rec['outputs'].append(save_output(pid,'balanced_teal_70',pixels,source,rec['roi_box'],
            {'compose':meta,'technical_plan':plans['balanced']},time.perf_counter()-start))
    assert set(r['route'] for r in rec['outputs'])==set(REUSED+NEW)
    assert sha(src)==row['sha256'] and pixel_sha(source)==source_hash
    rec['technical_plans']=plans
    rec['sheets']={}
    byroute={r['route']:r for r in rec['outputs']}
    for family,keys in {
        'technical':['original','technical_auto','technical_balanced','technical_mood','kodak_portra_400_70','auto_portra400_70'],
        'warm':['original','old_warm_film_70','kodak_portra_400_70','technical_balanced','balanced_portra400_70','auto_portra400_70'],
        'clean_cinema':['original','fuji_400h_70','old_teal_orange_70','technical_balanced','balanced_fuji400h_70','balanced_teal_70'],
    }.items():
        sheet=out/(family+'.sheet.jpg');detail=out/(family+'.detail.jpg')
        make_sheet([(k,HERE/byroute[k]['preview_path']) for k in keys],sheet,title=pid+' | '+family)
        make_sheet([(k,HERE/byroute[k]['crop_path']) for k in keys],detail,title=pid+' | '+family+' | native512')
        rec['sheets'][family]={'overview':str(sheet.relative_to(HERE)),'detail':str(detail.relative_to(HERE))}
    write_json(path,rec);print('DONE',pid,'auto dose',plans['auto']['dose'],flush=True)
    return rec


def run():
    verify_freeze();start=time.perf_counter()
    sources=json.loads((HERE/'source_candidates.json').read_text())['photos'];records=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run_photo,row) for row in sources]
        for future in concurrent.futures.as_completed(futures):
            records.append(future.result());print('PROGRESS',len(records),'/',len(sources),flush=True)
    order={r['id']:i for i,r in enumerate(sources)};records.sort(key=lambda r:order[r['id']])
    verify_freeze()
    receipt={'status':'native_technical_style_trial_complete_visual_QA_pending',
        'photo_count':len(records),'native_output_count':len(records)*len(REUSED+NEW),
        'route_order':REUSED+NEW,'photos':records,'elapsed_seconds':time.perf_counter()-start,
        'freeze_sha256':sha(HERE/'freeze.json'),'all_frozen_files_unchanged':True,
        'scope':'same24reused development RAW bases, technical policy frozen before candidate photos; manual vs auto explicit'}
    write_json(HERE/'run_receipt.json',receipt);print('COMPLETE',receipt['native_output_count'],flush=True)


if __name__=='__main__':
    try:run()
    except Exception:
        p=HERE/'attempt_failures';p.mkdir(exist_ok=True)
        write_json(p/(str(time.time_ns())+'.json'),{'traceback':traceback.format_exc(),'outputs_retained':True})
        raise
