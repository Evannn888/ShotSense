"""Explicit stronger manual endpoint; same previously viewed TRAIN inputs only."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PRIOR=HERE.with_name('style_recipe_v1')
CORE=HERE.with_name('style_lut_comparison_v3_raw')
LUT=HERE.with_name('style_lut_comparison_v1')
sys.path[:0]=[str(ROOT),str(HERE),str(LUT)]
import argparse
import concurrent.futures
from datetime import datetime,timezone
import hashlib
import io
import json
import multiprocessing
import shutil
import time
import traceback
import numpy as np
from PIL import Image
from src.photo_input import decode_photo
from src.photo_engine import encode_png
from src.film_style import analyze_style,compose
from technical_manual import analyze_manual,apply_manual,VERSION
from lut_engine import load_hald_png,apply_hald_uint8
from render_comparison import sha,pixel_sha,counters,make_sheet,ICC

IDS={'raw-'+p for p in ('a0072','a0133','a0472','a1305','a1417','a1603','a1788','a2009','a2754','a3663','a3746','a4485')}
REUSED=['original','old_warm_film_70','old_clean_film_70','old_teal_orange_70',
        'technical_balanced','balanced_portra400_70','balanced_fuji400h_70','balanced_teal_70']
NEW=['strong_manual','strong_portra400_70','strong_fuji400h_70','strong_teal_70']

def write_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.partial-'+str(time.time_ns()))
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def prepare_freeze():
    if (HERE/'freeze.json').exists() or (HERE/'results').exists():
        raise RuntimeError('Never refreeze after candidates')
    prior=json.loads((PRIOR/'source_candidates.json').read_text())
    rows=[r for r in prior['photos'] if r['id'] in IDS]
    assert len(rows)==12 and {r['id'] for r in rows}==IDS
    for r in rows:
        assert r['split']=='train' and r['source_kind']=='raw_baseline'
        assert (ROOT/r['path']).resolve().is_relative_to(CORE/'baselines')
        assert sha(ROOT/r['path'])==r['sha256']
    write_json(HERE/'source_candidates.json',{'version':'manual-strong-development-subset-v1','photos':rows,
        'parent_manifest_sha256':sha(PRIOR/'source_candidates.json'),
        'scope':'12 previously viewed development TRAIN bases; deliberately include already-good and atmospheric cases; not new heldout'})
    for folder in ('assets','licenses'):
        shutil.copytree(PRIOR/folder,HERE/folder,dirs_exist_ok=False)
    files=set(ROOT.glob('src/*.py'))
    files.update(HERE/n for n in ('PROTOCOL.md','technical_manual.py','test_technical_manual.py',
        'tests.log','tests.junit.xml','render_trial.py','source_candidates.json'))
    files.update(PRIOR/n for n in ('freeze.json','run_receipt.json','source_candidates.json','technical_base.py'))
    parent_freeze=json.loads((PRIOR/'freeze.json').read_text())
    files.update(ROOT/name for name in parent_freeze['files'] if 'split' in name)
    files.update(LUT/n for n in ('lut_engine.py','render_comparison.py'))
    for folder in ('assets','licenses'):
        files.update(p for p in (HERE/folder).rglob('*') if p.is_file())
    for row in rows:
        files.add(ROOT/row['raw_path'])
        files.add(ROOT/row['path']);rp=PRIOR/'results'/row['id']/'record.json';files.add(rp)
        by={r['route']:r for r in json.loads(rp.read_text())['outputs']}
        for route in REUSED:
            assert sha(PRIOR/by[route]['native_path'])==by[route]['file_sha256']
            files.update(PRIOR/by[route][field] for field in ('native_path','crop_path','preview_path'))
    payload={'created_utc':datetime.now(timezone.utc).isoformat(),'inference_not_started':True,
        'technical_version':VERSION,'photo_count':12,'route_order':REUSED+NEW,
        'files':{str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}}
    write_json(HERE/'freeze.json',payload)
    print('FROZEN',len(files),sha(HERE/'freeze.json'),flush=True)

def verify_freeze():
    freeze=json.loads((HERE/'freeze.json').read_text())
    assert freeze['technical_version']==VERSION and freeze['route_order']==REUSED+NEW
    for path,digest in freeze['files'].items():
        if sha(ROOT/path)!=digest:raise RuntimeError('Frozen file changed: '+path)

def save(pid,route,pixels,source,box,metadata):
    out=HERE/'results'/pid;native=out/(route+'.png');data=encode_png(pixels);native.write_bytes(data)
    with Image.open(io.BytesIO(data)) as decoded:
        assert decoded.info.get('srgb')==0 and decoded.mode=='RGB'
        assert decoded.size==(source.shape[1],source.shape[0]) and np.array_equal(np.asarray(decoded),pixels)
    preview=Image.fromarray(pixels);preview.thumbnail((1280,1280),Image.Resampling.LANCZOS)
    pp=out/(route+'.preview.jpg');preview.save(pp,quality=95,subsampling=0,icc_profile=ICC)
    l,t,r,b=box;cp=out/(route+'.crop.png');cp.write_bytes(encode_png(pixels[t:b,l:r]))
    return {'route':route,'native_path':str(native.relative_to(HERE)),
        'preview_path':str(pp.relative_to(HERE)),'crop_path':str(cp.relative_to(HERE)),
        'file_sha256':sha(native),'pixel_sha256':pixel_sha(pixels),
        'preview_file_sha256':sha(pp),'crop_file_sha256':sha(cp),
        'endpoint_counts':counters(source,pixels),'metadata':metadata,
        'native_dimensions_verified':True,'png_exact_roundtrip':True,'srgb_marker':True,
        'reused_from_prior_trial':False}

def run_photo(row):
    pid=row['id'];out=HERE/'results'/pid;out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise RuntimeError('Preserve existing output directory; do not overwrite: '+pid)
    src=ROOT/row['path'];assert sha(src)==row['sha256'];source,_=decode_photo(src);source_hash=pixel_sha(source)
    prior=json.loads((PRIOR/'results'/pid/'record.json').read_text());assert source_hash==prior['decoded_pixel_sha256']
    rec={k:prior[k] for k in ('id','category','source_path','source_sha256','decoded_pixel_sha256','size','icc_converted','roi_box','roi_reason')}
    rec.update({'source_kind':'raw_baseline','raw_path':row['raw_path'],'raw_sha256':row['raw_sha256'],
        'technical_version':VERSION,'outputs':[],'manual_only':True})
    old={r['route']:r for r in prior['outputs']}
    for route in REUSED:
        saved=dict(old[route])
        for field in ('native_path','preview_path','crop_path'):
            original=PRIOR/saved[field];target=HERE/saved[field];shutil.copy2(original,target)
            assert sha(original)==sha(target)
        saved.update({'reused_from_prior_trial':True,'prior_record_sha256':sha(PRIOR/'results'/pid/'record.json')})
        rec['outputs'].append(saved)
    plan=analyze_manual(source)
    _,zero=apply_manual(source,plan,strength=0);assert np.array_equal(zero,source);del zero
    meta,base=apply_manual(source,plan,strength=1.)
    rec['technical_plan']=plan
    rec['outputs'].append(save(pid,'strong_manual',base,source,rec['roi_box'],{'technical':meta,'technical_plan':plan,'style_strength':0.}))
    assets=json.loads((HERE/'assets/manifest.json').read_text())['assets']
    for route,aid in [('strong_portra400_70','kodak_portra_400'),('strong_fuji400h_70','fuji_400h')]:
        asset=next(a for a in assets if a['id']==aid);hald=load_hald_png(HERE/'assets'/asset['local_path'],metadata=asset)
        assert np.array_equal(apply_hald_uint8(base,hald,amount=0),base)
        pixels=apply_hald_uint8(base,hald,amount=.7)
        rec['outputs'].append(save(pid,route,pixels,source,rec['roi_box'],{'technical_plan':plan,
            'technical_pixel_sha256':pixel_sha(base),'technical_strength':1.,'style_strength':.7,'asset':aid,
            'composition':'source -> explicit manual stronger tone -> LUT70'}))
        del pixels,hald
    style=analyze_style(source,'teal_orange',technical_base=base,technical_version=VERSION)
    _,zero=compose(source,style,technical_base=base,technical_version=VERSION,technical_strength=0.,style_strength=0.)
    assert np.array_equal(zero,source);del zero
    _,tech_only=compose(source,style,technical_base=base,technical_version=VERSION,technical_strength=1.,style_strength=0.)
    assert np.array_equal(tech_only,base);del tech_only
    meta,pixels=compose(source,style,technical_base=base,technical_version=VERSION,technical_strength=1.,style_strength=.7)
    rec['outputs'].append(save(pid,'strong_teal_70',pixels,source,rec['roi_box'],{'compose':meta,'technical_plan':plan}))
    assert sha(src)==row['sha256'] and pixel_sha(source)==source_hash
    assert {r['route'] for r in rec['outputs']}==set(REUSED+NEW)
    by={r['route']:r for r in rec['outputs']};rec['sheets']={}
    for family,keys in {
        'technical':['original','technical_balanced','strong_manual'],
        'warm':['original','old_warm_film_70','balanced_portra400_70','technical_balanced','strong_manual','strong_portra400_70'],
        'clean_cinema':['original','balanced_fuji400h_70','balanced_teal_70','strong_manual','strong_fuji400h_70','strong_teal_70'],
    }.items():
        sp=out/(family+'.sheet.jpg');dp=out/(family+'.detail.jpg')
        make_sheet([(k,HERE/by[k]['preview_path']) for k in keys],sp,title=pid+' | manual diagnostic | '+family)
        make_sheet([(k,HERE/by[k]['crop_path']) for k in keys],dp,title=pid+' | native512 | '+family)
        rec['sheets'][family]={'overview':str(sp.relative_to(HERE)),'detail':str(dp.relative_to(HERE))}
    write_json(out/'record.json',rec);print('DONE',pid,flush=True);return rec

def run():
    verify_freeze();start=time.perf_counter();rows=json.loads((HERE/'source_candidates.json').read_text())['photos']
    assert len(rows)==12 and {r['id'] for r in rows}==IDS
    with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        records=list(pool.map(run_photo,rows))
    verify_freeze()
    write_json(HERE/'run_receipt.json',{'status':'manual_diagnostic_native_complete_visual_QA_pending',
        'photo_count':12,'native_output_count':144,'route_order':REUSED+NEW,'photos':records,
        'elapsed_seconds':time.perf_counter()-start,'freeze_sha256':sha(HERE/'freeze.json'),
        'all_frozen_files_unchanged':True,'scope':'12 previously seen TRAIN development sources; explicit manual endpoint, not automatic acceptance'})
    print('COMPLETE144',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--freeze',action='store_true');args=parser.parse_args()
    try:prepare_freeze() if args.freeze else run()
    except Exception:
        folder=HERE/'attempt_failures';folder.mkdir(exist_ok=True)
        write_json(folder/(str(time.time_ns())+'.json'),{'traceback':traceback.format_exc(),'partial_outputs_preserved':True})
        raise
