"""Frozen scene-evidence continuation; only selected TRAIN baseline inputs."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = HERE.with_name('style_recipe_v1')
CORE = HERE.with_name('style_lut_comparison_v3_raw')
LUT_V1 = HERE.with_name('style_lut_comparison_v1')
sys.path[:0] = [str(ROOT), str(PRIOR), str(LUT_V1)]
import argparse
import concurrent.futures
import copy
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import importlib.metadata
import io
import json
import multiprocessing
import platform
import shutil
import time
import traceback
import cv2
import numpy as np
import torch
from PIL import Image
from src.photo_input import decode_photo
from src.photo_engine import encode_png
from src.film_style import analyze_style, compose
from src.scene_policy import analyze_scene, MODEL_SHA, TEXT_SHA, BUNDLE, VERSION as SCENE_VERSION
from technical_base import analyze_technical, apply_technical, VERSION as TECH_VERSION
from lut_engine import load_hald_png, apply_hald_uint8
from render_comparison import sha, pixel_sha, counters, make_sheet, ICC

VERSION = 'scene-evidence-trial-v2.0.0'
REUSED = ['original', 'old_warm_film_70', 'old_clean_film_70', 'old_teal_orange_70',
          'kodak_portra_400_70', 'fuji_400h_70', 'technical_auto', 'auto_portra400_70']
NEW = ['scene_technical_auto', 'scene_portra400_70', 'scene_fuji400h_70', 'scene_teal_70']
FAMILIES = {
    'technical': ['original', 'technical_auto', 'scene_technical_auto',
                  'auto_portra400_70', 'scene_portra400_70', 'scene_fuji400h_70'],
    'warm': ['original', 'old_warm_film_70', 'kodak_portra_400_70',
             'auto_portra400_70', 'scene_technical_auto', 'scene_portra400_70'],
    'clean': ['original', 'old_clean_film_70', 'fuji_400h_70',
              'technical_auto', 'scene_technical_auto', 'scene_fuji400h_70'],
    'cinema': ['original', 'old_teal_orange_70', 'technical_auto',
               'scene_technical_auto', 'scene_portra400_70', 'scene_teal_70'],
}
PREPROCESS = {
    'source': 'exact decoded native baseline uint8 encoded sRGB; no style/WB/extra resize',
    'center_crop': 'short side256 bicubic, round-centered256x256 crop',
    'full_frame': 'Pillow ImageOps.pad256x256 bicubic gray127 centered',
    'tensor': 'float32 NCHW /255; no extra normalization; normalized512D embedding',
    'scores': 'cosine against frozen15x512 text vectors; not probabilities/intent',
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial-' + str(time.time_ns()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def runtime():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': {name: importlib.metadata.version(name) for name in
                         ('numpy', 'Pillow', 'onnxruntime', 'opencv-python-headless', 'torch', 'colour-science')},
            'provider': 'CPUExecutionProvider', 'ort_intra_op_threads': 1,
            'ort_inter_op_threads': 1, 'workers': 2, 'library_threads': 1}


def check_sources(document):
    rows = document['photos']
    if len(rows) != 24 or len({row['id'] for row in rows}) != 24:
        raise ValueError('Exactly24 unique approved train sources required')
    for row in rows:
        if row.get('split') != 'train' or row.get('source_kind') != 'raw_baseline':
            raise ValueError('Only approved TRAIN RAW baselines allowed: ' + row['id'])
        if not (ROOT / row['path']).resolve().is_relative_to(CORE / 'baselines'):
            raise ValueError('Source must be existing core baseline PNG')
        if sha(ROOT / row['path']) != row['sha256']:
            raise ValueError('Source SHA mismatch: ' + row['id'])
    return rows


def freeze():
    if (HERE / 'freeze.json').exists() or (HERE / 'results').exists():
        raise RuntimeError('Refuse refreeze or freeze after candidate outputs')
    for name in ('source_candidates.json',):
        if (HERE / name).exists():
            if sha(HERE / name) != sha(PRIOR / name):
                raise RuntimeError('Existing local manifest differs from frozen prior')
        else:
            shutil.copy2(PRIOR / name, HERE / name)
    for name in ('assets', 'licenses'):
        target = HERE / name
        if not target.exists():
            shutil.copytree(PRIOR / name, target)
    document = json.loads((HERE / 'source_candidates.json').read_text())
    rows = check_sources(document)
    files = set(ROOT.glob('src/*.py'))
    files.update([HERE / 'PROTOCOL.md', HERE / 'preflight_notes.json', Path(__file__).resolve(), HERE / 'source_candidates.json',
                  PRIOR / 'technical_base.py', PRIOR / 'freeze.json', PRIOR / 'source_candidates.json',
                  PRIOR / 'run_receipt.json', LUT_V1 / 'lut_engine.py', LUT_V1 / 'render_comparison.py',
                  BUNDLE / 'mobileclip2_s0_image_fp32.onnx', BUNDLE / 'text_embeddings.npy'])
    research = HERE.with_name('scene_analysis_research_v1')
    files.update(research / n for n in ('mobileclip2-manifest.json', 'mobileclip2-LICENSE',
                                       'text_embedding_manifest.json', 'mobileclip_prompts.json'))
    for directory in (HERE / 'assets', HERE / 'licenses'):
        files.update(path for path in directory.rglob('*') if path.is_file())
    for row in rows:
        files.add(ROOT / row['path'])
        files.add(CORE / 'baselines' / row['id'] / 'record.json')
        path = PRIOR / 'results' / row['id'] / 'record.json'
        files.add(path)
        record = json.loads(path.read_text())
        if record['source_sha256'] != row['sha256']:
            raise ValueError('Prior control source mismatch')
        outputs = {item['route']: item for item in record['outputs']}
        for route in REUSED:
            item = outputs[route]
            if sha(PRIOR / item['native_path']) != item['file_sha256']:
                raise ValueError('Prior native control SHA mismatch')
            files.update(PRIOR / item[field] for field in ('native_path', 'preview_path', 'crop_path'))
    if sha(BUNDLE / 'mobileclip2_s0_image_fp32.onnx') != MODEL_SHA:
        raise ValueError('Pinned model mismatch')
    if sha(BUNDLE / 'text_embeddings.npy') != TEXT_SHA:
        raise ValueError('Pinned text mismatch')
    payload = {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
               'inference_not_started': True, 'photo_count': len(rows), 'source_split': 'train',
               'route_order': REUSED + NEW, 'runtime': runtime(), 'preprocessing': PREPROCESS,
               'files': {str(path.relative_to(ROOT)): sha(path) for path in sorted(files)}}
    write_json(HERE / 'freeze.json', payload)
    print('FROZEN', len(payload['files']), 'files', sha(HERE / 'freeze.json'), flush=True)


def verify_freeze():
    saved = json.loads((HERE / 'freeze.json').read_text())
    if saved['runtime'] != runtime() or saved['route_order'] != REUSED + NEW:
        raise RuntimeError('Runtime/routes differ from freeze')
    for name, digest in saved['files'].items():
        if sha(ROOT / name) != digest:
            raise RuntimeError('Frozen file changed: ' + name)


def source_binding(row, source):
    return {'id': row['id'], 'source_id': row['source_id'], 'split': row['split'],
            'path': row['path'], 'file_sha256': row['sha256'],
            'decoded_pixel_sha256': pixel_sha(source),
            'size': [int(source.shape[1]), int(source.shape[0])],
            'raw_path': row['raw_path'], 'raw_sha256': row['raw_sha256']}


def evidence_binding(source):
    recognizer = {'version': SCENE_VERSION, 'model': 'MobileCLIP2-S0',
                  'model_sha256': MODEL_SHA, 'text_sha256': TEXT_SHA,
                  'scene_code_sha256': sha(ROOT / 'src/scene_policy.py'),
                  'decoder_code_sha256': sha(ROOT / 'src/photo_input.py'),
                  'technical_code_sha256': sha(PRIOR / 'technical_base.py'),
                  'preprocessing': PREPROCESS, 'runtime': runtime()}
    payload = {'source': source, 'recognizer': recognizer,
               'freeze_sha256': sha(HERE / 'freeze.json')}
    return payload, hashlib.sha256(canonical(payload).encode()).hexdigest()


def save_output(pid, route, pixels, source, box, metadata, elapsed, technical_base=None):
    if pixels.dtype != np.uint8 or pixels.shape != source.shape:
        raise ValueError('Native output format mismatch')
    out = HERE / 'results' / pid
    native = out / (route + '.png')
    data = encode_png(pixels)
    native.write_bytes(data)
    with Image.open(io.BytesIO(data)) as decoded:
        if (decoded.info.get('srgb') != 0 or decoded.mode != 'RGB'
                or decoded.size != (source.shape[1], source.shape[0])
                or not np.array_equal(np.asarray(decoded), pixels)):
            raise ValueError('PNG roundtrip/sRGB/native mismatch')
    preview = Image.fromarray(pixels)
    preview.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    preview_path = out / (route + '.preview.jpg')
    preview.save(preview_path, quality=95, subsampling=0, icc_profile=ICC)
    with Image.open(preview_path) as check:
        if check.info.get('icc_profile') != ICC or max(check.size) > 1280:
            raise ValueError('Preview profile/size mismatch')
    l, t, r, b = box
    crop_path = out / (route + '.crop.png')
    crop_path.write_bytes(encode_png(pixels[t:b, l:r]))
    record = {'route': route, 'native_path': str(native.relative_to(HERE)),
              'preview_path': str(preview_path.relative_to(HERE)),
              'crop_path': str(crop_path.relative_to(HERE)),
              'file_sha256': sha(native), 'pixel_sha256': pixel_sha(pixels),
              'preview_file_sha256': sha(preview_path), 'crop_file_sha256': sha(crop_path),
              'native_dimensions_verified': True, 'png_exact_roundtrip': True,
              'srgb_marker': True, 'endpoint_counts': counters(source, pixels),
              'metadata': metadata, 'render_seconds': elapsed,
              'reused_from_core': False, 'reused_from_prior_trial': False}
    if technical_base is not None:
        record['technical_endpoint_counts'] = counters(technical_base, pixels)
        record['technical_endpoint_reference_pixel_sha256'] = pixel_sha(technical_base)
    return record


@lru_cache(maxsize=1)
def luts():
    assets = json.loads((HERE / 'assets/manifest.json').read_text())['assets']
    return {item['id']: load_hald_png(HERE / 'assets' / item['local_path'], metadata=item)
            for item in assets if item['id'] in ('kodak_portra_400', 'fuji_400h')}


def verify_completed(row, source, path):
    record = json.loads(path.read_text())
    binding = source_binding(row, source)
    payload, key = evidence_binding(binding)
    evidence_path = HERE / record['scene_evidence_path']
    if sha(evidence_path) != record['scene_evidence_sha256']:
        raise ValueError('Completed evidence file changed')
    wrapper = json.loads(evidence_path.read_text())
    if wrapper['cache_key'] != key or wrapper['cache_key_payload'] != payload:
        raise ValueError('Completed evidence source/freeze/runtime mismatch')
    plan = analyze_technical(source, evidence=wrapper['evidence'], mode='auto')
    if plan != record['technical_plans']['auto']:
        raise ValueError('Completed plan differs from real evidence')
    if {item['route'] for item in record['outputs']} != set(REUSED + NEW):
        raise ValueError('Completed route set differs')
    prior = json.loads((PRIOR / 'results' / row['id'] / 'record.json').read_text())
    controls = {item['route']: item for item in prior['outputs']}
    for item in record['outputs']:
        for field, hashfield in (('native_path', 'file_sha256'), ('preview_path', 'preview_file_sha256'),
                                 ('crop_path', 'crop_file_sha256')):
            if sha(HERE / item[field]) != item[hashfield]:
                raise ValueError('Completed output changed')
            if item['route'] in REUSED and sha(HERE / item[field]) != sha(PRIOR / controls[item['route']][field]):
                raise ValueError('Completed control differs from prior')
    for family in record['sheets'].values():
        for kind in ('overview', 'detail'):
            if sha(HERE / family[kind]) != family[kind + '_sha256']:
                raise ValueError('Completed sheet changed')
    print('REUSE', row['id'], flush=True)
    return record


def run_photo(row):
    total_start = time.perf_counter()
    pid = row['id']
    src = ROOT / row['path']
    if sha(src) != row['sha256']:
        raise ValueError('Baseline changed before processing')
    start = time.perf_counter()
    source, profile = decode_photo(src)
    decode_seconds = time.perf_counter() - start
    source_hash = pixel_sha(source)
    out = HERE / 'results' / pid
    path = out / 'record.json'
    if path.is_file():
        return verify_completed(row, source, path)
    if out.exists() and any(out.iterdir()):
        archive = HERE / 'attempt_failures'
        archive.mkdir(exist_ok=True)
        out.rename(archive / (pid + '-partial-' + str(time.time_ns())))
    out.mkdir(parents=True, exist_ok=True)
    prior_path = PRIOR / 'results' / pid / 'record.json'
    prior = json.loads(prior_path.read_text())
    if source_hash != prior['decoded_pixel_sha256']:
        raise ValueError('Decoded source differs from prior trial')
    record = {key: prior[key] for key in ('id', 'category', 'source_path', 'source_sha256',
              'decoded_pixel_sha256', 'size', 'icc_converted', 'roi_box', 'roi_reason')}
    record.update({'raw_path': row['raw_path'], 'raw_sha256': row['raw_sha256'],
                   'split': 'train', 'source_id': row['source_id'], 'source_kind': 'raw_baseline',
                   'outputs': [], 'technical_version': TECH_VERSION, 'scene_version': SCENE_VERSION,
                   'prior_record_path': str(prior_path.relative_to(ROOT)),
                   'prior_record_sha256': sha(prior_path), 'icc_converted': profile})
    payload, cache_key = evidence_binding(source_binding(row, source))
    start = time.perf_counter()
    evidence = analyze_scene(source)
    analysis_seconds = time.perf_counter() - start
    wrapper = {'version': VERSION, 'cache_key': cache_key, 'cache_key_payload': payload,
               'source': payload['source'], 'recognizer': payload['recognizer'],
               'freeze_sha256': payload['freeze_sha256'], 'evidence': evidence,
               'analysis_wall_seconds': analysis_seconds}
    evidence_path = out / 'scene_evidence.json'
    write_json(evidence_path, wrapper)
    evidence_ref = {'scene_evidence_path': str(evidence_path.relative_to(HERE)),
                    'scene_evidence_sha256': sha(evidence_path),
                    'scene_evidence_cache_key': cache_key}
    record.update(evidence_ref)
    for route in REUSED:
        item = copy.deepcopy(next(item for item in prior['outputs'] if item['route'] == route))
        for field, hashfield in (('native_path', 'file_sha256'), ('preview_path', 'preview_file_sha256'),
                                 ('crop_path', 'crop_file_sha256')):
            original = PRIOR / item[field]
            target = HERE / item[field]
            shutil.copy2(original, target)
            if sha(original) != sha(target):
                raise ValueError('Control byte copy mismatch')
            item[hashfield] = sha(target)
        item['reused_from_prior_trial'] = True
        item['prior_trial_root'] = str(PRIOR.relative_to(ROOT))
        record['outputs'].append(item)
    start = time.perf_counter()
    plan = analyze_technical(source, evidence=evidence, mode='auto')
    zero_meta, zero = apply_technical(source, plan, strength=0.)
    if not np.array_equal(zero, source):
        raise ValueError('Technical zero strength differs from source')
    with Image.open(io.BytesIO(encode_png(zero))) as check:
        if check.info.get('srgb') != 0 or not np.array_equal(np.asarray(check), source):
            raise ValueError('Zero strength PNG roundtrip differs')
    del zero
    technical_meta, base = apply_technical(source, plan)
    technical_hash = pixel_sha(base)
    technical_seconds = time.perf_counter() - start
    common = {**evidence_ref, 'technical_plan': plan, 'technical_version': TECH_VERSION,
              'technical_strength': 1., 'technical_pixel_sha256': technical_hash,
              'scene_semantics': 'Source cosine constraints; not exposure/illuminant/intent truth'}
    record['outputs'].append(save_output(pid, 'scene_technical_auto', base, source,
        record['roi_box'], {**common, 'technical': technical_meta, 'style_strength': 0.}, technical_seconds))
    identity_checks = {'technical_zero_is_source': True, 'technical_zero_png_roundtrip_exact': True,
                       'technical_zero_metadata': zero_meta}
    for route, asset in (('scene_portra400_70', 'kodak_portra_400'),
                         ('scene_fuji400h_70', 'fuji_400h')):
        start = time.perf_counter()
        zero = apply_hald_uint8(base, luts()[asset], amount=0.)
        if not np.array_equal(zero, base):
            raise ValueError('LUT zero differs from exact technical base')
        del zero
        pixels = apply_hald_uint8(base, luts()[asset], amount=.7)
        metadata = {**common, 'asset': asset, 'style_strength': .7,
                    'composition': 'source -> shared scene-auto technical -> Hald70',
                    'endpoint_policy': 'technical guarded; faithful LUT endpoints measured without restoration'}
        record['outputs'].append(save_output(pid, route, pixels, source, record['roi_box'],
                                             metadata, time.perf_counter() - start, base))
        identity_checks[asset + '_zero_is_technical'] = True
        del pixels
    start = time.perf_counter()
    style_plan = analyze_style(source, 'teal_orange', technical_base=base, technical_version=TECH_VERSION)
    compose_meta, pixels = compose(source, style_plan, technical_base=base,
                                   technical_version=TECH_VERSION, technical_strength=1., style_strength=.7)
    _, zero = compose(source, style_plan, technical_base=base, technical_version=TECH_VERSION,
                      technical_strength=0., style_strength=0.)
    if not np.array_equal(zero, source):
        raise ValueError('Compose zero axes differs from source')
    del zero
    _, technical_only = compose(source, style_plan, technical_base=base, technical_version=TECH_VERSION,
                                technical_strength=1., style_strength=0.)
    if not np.array_equal(technical_only, base):
        raise ValueError('Compose technical-only differs from shared base')
    del technical_only
    identity_checks.update({'compose_zero_axes_is_source': True, 'compose_technical_only_is_base': True})
    record['outputs'].append(save_output(pid, 'scene_teal_70', pixels, source, record['roi_box'],
                         {**common, 'compose': compose_meta, 'style_plan': style_plan,
                          'style_strength': .7}, time.perf_counter() - start, base))
    del pixels
    if {item['route'] for item in record['outputs']} != set(REUSED + NEW):
        raise ValueError('Incomplete route set')
    record['technical_plans'] = {'auto': plan}
    record['scene_summary'] = plan['scene_evidence']
    record['zero_identity_checks'] = identity_checks
    record['sheets'] = {}
    byroute = {item['route']: item for item in record['outputs']}
    for family, routes in FAMILIES.items():
        overview, detail = out / (family + '.sheet.jpg'), out / (family + '.detail.jpg')
        make_sheet([(route, HERE / byroute[route]['preview_path']) for route in routes], overview,
                   title=pid + ' | ' + family + ' | source-only scene evidence')
        make_sheet([(route, HERE / byroute[route]['crop_path']) for route in routes], detail,
                   title=pid + ' | ' + family + ' | native512')
        record['sheets'][family] = {'overview': str(overview.relative_to(HERE)),
                                    'detail': str(detail.relative_to(HERE)),
                                    'overview_sha256': sha(overview), 'detail_sha256': sha(detail)}
    if sha(src) != row['sha256'] or pixel_sha(source) != source_hash:
        raise ValueError('Source changed during processing')
    record['timing'] = {'decode_seconds': decode_seconds, 'scene_analysis_seconds': analysis_seconds,
                        'technical_analysis_apply_and_zero_seconds': technical_seconds,
                        'total_source_seconds': time.perf_counter() - total_start}
    write_json(path, record)
    print('DONE', pid, 'scene', plan['scene_evidence']['kind'], 'dose', plan['dose'],
          'seconds', round(record['timing']['total_source_seconds'], 2), flush=True)
    return record


def init_worker():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run():
    verify_freeze()
    started = time.perf_counter()
    rows = check_sources(json.loads((HERE / 'source_candidates.json').read_text()))
    records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2,
            mp_context=multiprocessing.get_context('spawn'), initializer=init_worker) as pool:
        futures = [pool.submit(run_photo, row) for row in rows]
        for future in concurrent.futures.as_completed(futures):
            records.append(future.result())
            print('PROGRESS', len(records), '/', len(rows), flush=True)
    order = {row['id']: index for index, row in enumerate(rows)}
    records.sort(key=lambda record: order[record['id']])
    verify_freeze()
    summaries = [record['scene_summary'] for record in records]
    receipt = {'status': 'native_scene_evidence_trial_complete_independent_visual_QA_pending',
               'version': VERSION, 'photo_count': len(records),
               'native_output_count': len(records) * len(REUSED + NEW),
               'new_native_output_count': len(records) * len(NEW),
               'byte_exact_control_native_count': len(records) * len(REUSED),
               'route_order': REUSED + NEW, 'photos': records,
               'elapsed_seconds': time.perf_counter() - started,
               'freeze_sha256': sha(HERE / 'freeze.json'), 'all_frozen_files_unchanged': True,
               'scene_kind_counts': {kind: sum(summary['kind'] == kind for summary in summaries)
                                     for kind in sorted({summary['kind'] for summary in summaries})},
               'scene_available_count': sum(json.loads((HERE / record['scene_evidence_path']).read_text())
                                             ['evidence']['status'] == 'available' for record in records),
               'scope': 'same24TRAIN RAW baselines; unchanged real two-view evidence -> unchanged technical policy; development-only, no WB or intent truth'}
    write_json(HERE / 'run_receipt.json', receipt)
    print('COMPLETE', receipt['native_output_count'], 'native PNGs;', receipt['scene_kind_counts'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    try:
        freeze() if args.freeze else run()
    except Exception:
        failure_dir = HERE / 'attempt_failures'
        failure_dir.mkdir(exist_ok=True)
        write_json(failure_dir / (str(time.time_ns()) + '.json'),
                   {'traceback': traceback.format_exc(), 'outputs_retained': True,
                    'argv': sys.argv, 'utc': datetime.now(timezone.utc).isoformat()})
        raise
