"""Frozen8-source WB-only diagnostic: save color_base, discard adjusted."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CORE = HERE.with_name('style_lut_comparison_v3_raw')
PRIOR = HERE.with_name('style_recipe_v1')
LUT_V1 = HERE.with_name('style_lut_comparison_v1')
sys.path[:0] = [str(ROOT), str(HERE), str(LUT_V1)]
import argparse
import concurrent.futures
import copy
from datetime import datetime, timezone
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
from src.color_lighting_candidate import correct, recompose
from src.white_balance import BUNDLE as WB_BUNDLE, MODEL_SHA as WB_MODEL_SHA, REVISION as WB_REVISION
from evidence_binding import (IDS, SCENE, SCENE_FREEZE_SHA, SCENE_RECEIPT_SHA,
    context, load_bound_evidence, canonical, sha, pixel_sha, verify_training)
from render_comparison import counters, make_sheet, ICC

VERSION = 'wb-only-diagnostic-v4.0.0'
ROUTES = ['original', 'wb_only']
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial-' + str(time.time_ns()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def runtime():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': {name: importlib.metadata.version(name) for name in
                ('numpy', 'Pillow', 'onnxruntime', 'opencv-python-headless', 'torch', 'colour-science')},
            'provider': 'CPUExecutionProvider', 'workers': 2, 'library_threads': 1,
            'ort_intra_op_threads': 1, 'ort_inter_op_threads': 1}


def source_stats(source):
    h, w = source.shape[:2]
    sample = source[::max(1, (h + 255) // 256), ::max(1, (w + 255) // 256)].astype(np.float32) / 255.
    y = sample @ LUMA
    return {'sample_size': [int(sample.shape[1]), int(sample.shape[0])],
            'encoded_luma_q10_q50_q90': [float(v) for v in np.percentile(y, [10, 50, 90])],
            'mean_encoded_rgb': [float(v) for v in sample.mean(axis=(0, 1))],
            'meaning': 'source-only encoded-sRGB statistics, not illuminant or physical exposure'}


def change_stats(source, output):
    max_channel = max_luma = 0.
    abs_sum = np.zeros(3, dtype=np.float64)
    new_allwhite = 0
    for top in range(0, len(source), 128):
        a, b = source[top:top + 128], output[top:top + 128]
        delta = b.astype(np.float32) - a.astype(np.float32)
        abs_sum += np.abs(delta).sum(axis=(0, 1), dtype=np.float64)
        max_channel = max(max_channel, float(np.abs(delta).max()))
        max_luma = max(max_luma, float(np.abs(delta @ LUMA).max()))
        new_allwhite += int((np.all(b == 255, axis=-1) & ~np.all(a == 255, axis=-1)).sum())
    n = source.shape[0] * source.shape[1]
    endpoint = counters(source, output)
    return {**endpoint, 'maximum_channel_change_codes': max_channel,
            'maximum_encoded_luma_change_codes': max_luma,
            'mean_absolute_channel_change_codes': (abs_sum / n).tolist(),
            'new_allwhite_pixels_measured_only': new_allwhite,
            'changed_fraction': endpoint['changed_pixels'] / n,
            'identity': endpoint['changed_pixels'] == 0}


def freeze():
    if (HERE / 'freeze.json').exists() or (HERE / 'results').exists():
        raise RuntimeError('No refreeze and no WB outputs before freeze')
    trusted = context()
    tests = json.loads((HERE / 'evidence_validation_tests.json').read_text())
    if (tests['status'] != 'passed' or tests['cross_source_rejections'] != 56
            or tests['model_session_construction_calls'] != 0
            or tests['test_code_sha256'] != sha(HERE / 'test_evidence_binding.py')
            or tests['adapter_sha256'] != sha(HERE / 'evidence_binding.py')):
        raise RuntimeError('Current code requires passing no-inference source-binding tests')
    document = copy.deepcopy(trusted['document'])
    document['photos'] = [copy.deepcopy(trusted['source_rows'][identity]) for identity in IDS]
    document.update({'photo_count': len(IDS), 'selected_ids': list(IDS), 'parent_photo_count': 24,
                     'parent_source_manifest': str((SCENE / 'source_candidates.json').relative_to(ROOT)),
                     'parent_source_manifest_sha256': sha(SCENE / 'source_candidates.json'),
                     'scope': 'exact8 already reviewed TRAIN native RAW baselines; WB-only feasibility',
                     'category_counts': {category: sum(row['category'] == category for row in document['photos'])
                        for category in sorted({row['category'] for row in document['photos']})}})
    write_json(HERE / 'source_candidates.json', document)
    protected = json.loads((PRIOR / 'before_source_manifest.json').read_text())
    if len(protected) != 12:
        raise RuntimeError('Expected existing12 app/source protection hashes')
    for name, digest in protected.items():
        if sha(ROOT / name) != digest:
            raise RuntimeError('Existing app protection changed: ' + name)
    shutil.copy2(PRIOR / 'before_source_manifest.json', HERE / 'before_source_manifest.json')
    if not (HERE / 'licenses').exists():
        shutil.copytree(CORE / 'licenses', HERE / 'licenses')
    if sha(WB_BUNDLE / 'awb_fp32.onnx') != WB_MODEL_SHA:
        raise RuntimeError('WB pinned ONNX mismatch')
    wb_manifest = json.loads((WB_BUNDLE / 'manifest.json').read_text())
    if wb_manifest['revision'] != WB_REVISION or wb_manifest['files']['awb_fp32.onnx']['sha256'] != WB_MODEL_SHA:
        raise RuntimeError('WB pinned manifest mismatch')
    validations = []
    files = set(ROOT.glob('src/*.py'))
    files.update(ROOT / name for name in protected)
    files.update(HERE / name for name in ('PROTOCOL.md', 'renderer.py', 'evidence_binding.py',
                 'test_evidence_binding.py', 'evidence_validation_tests.json', 'source_candidates.json',
                 'before_source_manifest.json', 'source_only_visual_review.json'))
    files.update(path for path in (HERE / 'licenses').rglob('*') if path.is_file())
    files.update(WB_BUNDLE / name for name in ('awb_fp32.onnx', 'manifest.json', 'LICENSE.md', 'README.md'))
    files.update([SCENE / 'freeze.json', SCENE / 'run_receipt.json', SCENE / 'source_candidates.json',
                  SCENE / 'renderer.py' if (SCENE / 'renderer.py').exists() else SCENE / 'render_trial.py',
                  PRIOR / 'freeze.json', CORE / 'preparation_freeze.json', CORE / 'baseline_receipt.json',
                  LUT_V1 / 'render_comparison.py'])
    files.update(ROOT / ref['path'] for ref in document['split_manifests'])
    scene_bundle = ROOT / 'data/user_photo_diagnostics/scene-analysis-research-v1'
    files.update(scene_bundle / name for name in ('mobileclip2_s0_image_fp32.onnx', 'text_embeddings.npy'))
    for row in document['photos']:
        raw, base = ROOT / row['raw_path'], ROOT / row['path']
        if sha(raw) != row['raw_sha256'] or sha(base) != row['sha256']:
            raise RuntimeError('RAW/base source hash mismatch')
        rgb, _ = decode_photo(base)
        _, proof = load_bound_evidence(row, rgb)
        validations.append(proof)
        files.update([raw, base, ROOT / row['baseline_record_path'],
                      SCENE / 'results' / row['id'] / 'record.json',
                      SCENE / 'results' / row['id'] / 'scene_evidence.json'])
        path = CORE / 'results' / row['id'] / 'record.json'
        record = json.loads(path.read_text())
        original = next(item for item in record['outputs'] if item['route'] == 'original')
        if sha(CORE / original['native_path']) != original['file_sha256']:
            raise RuntimeError('Original control hash mismatch')
        files.add(path)
        files.update(CORE / original[field] for field in ('native_path', 'preview_path', 'crop_path'))
    write_json(HERE / 'source_validation.json', {'status': 'passed_before_WB_inference',
               'training': trusted['training'], 'wb_inference_performed': False,
               'scene_inference_performed': False, 'photos': validations})
    files.add(HERE / 'source_validation.json')
    payload = {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
               'WB_inference_not_started': True, 'photo_count': len(IDS), 'selected_ids': list(IDS),
               'route_order': ROUTES, 'runtime': runtime(),
               'prior_scene_freeze_sha256': SCENE_FREEZE_SHA,
               'prior_scene_receipt_sha256': SCENE_RECEIPT_SHA,
               'files': {str(path.relative_to(ROOT)): sha(path) for path in sorted(files)}}
    write_json(HERE / 'freeze.json', payload)
    print('FROZEN', len(files), 'files', sha(HERE / 'freeze.json'), flush=True)


def verify_freeze():
    frozen = json.loads((HERE / 'freeze.json').read_text())
    if frozen['runtime'] != runtime() or frozen['selected_ids'] != list(IDS):
        raise RuntimeError('Frozen runtime/selection mismatch')
    for name, digest in frozen['files'].items():
        if sha(ROOT / name) != digest:
            raise RuntimeError('Frozen input changed: ' + name)


def save_wb(pid, pixels, source, box, metadata, seconds):
    folder = HERE / 'results' / pid
    native, preview_path, crop_path = [folder / name for name in
        ('wb_only.png', 'wb_only.preview.jpg', 'wb_only.crop.png')]
    data = encode_png(pixels)
    native.write_bytes(data)
    with Image.open(io.BytesIO(data)) as check:
        if (check.mode != 'RGB' or check.info.get('srgb') != 0
                or check.size != (source.shape[1], source.shape[0])
                or not np.array_equal(np.asarray(check), pixels)):
            raise RuntimeError('WB native PNG exact/sRGB/geometry verification failed')
    preview = Image.fromarray(pixels)
    preview.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    preview.save(preview_path, quality=95, subsampling=0, icc_profile=ICC)
    with Image.open(preview_path) as check:
        if check.info.get('icc_profile') != ICC or max(check.size) > 1280:
            raise RuntimeError('WB preview profile/size mismatch')
    l, t, r, b = box
    crop_path.write_bytes(encode_png(pixels[t:b, l:r]))
    with Image.open(crop_path) as check:
        if check.info.get('srgb') != 0 or not np.array_equal(np.asarray(check), pixels[t:b, l:r]):
            raise RuntimeError('WB native crop exactness failed')
    return {'route': 'wb_only', 'native_path': str(native.relative_to(HERE)),
            'preview_path': str(preview_path.relative_to(HERE)), 'crop_path': str(crop_path.relative_to(HERE)),
            'file_sha256': sha(native), 'pixel_sha256': pixel_sha(pixels),
            'preview_file_sha256': sha(preview_path), 'crop_file_sha256': sha(crop_path),
            'native_dimensions_verified': True, 'png_exact_roundtrip': True, 'srgb_marker': True,
            'metadata': metadata, 'endpoint_counts': counters(source, pixels),
            'render_seconds': seconds, 'reused_from_core': False}


def verify_completed(row, source, path, proof):
    record = json.loads(path.read_text())
    if record['evidence_binding'] != proof or record['decoded_pixel_sha256'] != pixel_sha(source):
        raise RuntimeError('Completed record source/evidence mismatch')
    if [item['route'] for item in record['outputs']] != ROUTES:
        raise RuntimeError('Completed route mismatch')
    for item in record['outputs']:
        for field, key in (('native_path', 'file_sha256'), ('preview_path', 'preview_file_sha256'), ('crop_path', 'crop_file_sha256')):
            if sha(HERE / item[field]) != item[key]:
                raise RuntimeError('Completed output changed')
    if sha(HERE / record['scene_evidence_path']) != record['scene_evidence_sha256']:
        raise RuntimeError('Completed local evidence changed')
    print('REUSE', row['id'], flush=True)
    return record


def run_photo(row):
    started = time.perf_counter()
    pid = row['id']
    base_path = ROOT / row['path']
    if sha(base_path) != row['sha256']:
        raise RuntimeError('Source changed before WB')
    source, profile = decode_photo(base_path)
    source_hash = pixel_sha(source)
    evidence, proof = load_bound_evidence(row, source)
    folder = HERE / 'results' / pid
    path = folder / 'record.json'
    if path.exists():
        return verify_completed(row, source, path, proof)
    if folder.exists() and any(folder.iterdir()):
        attempts = HERE / 'attempt_failures'; attempts.mkdir(exist_ok=True)
        folder.rename(attempts / (pid + '-partial-' + str(time.time_ns())))
    folder.mkdir(parents=True, exist_ok=True)
    prior_path = CORE / 'results' / pid / 'record.json'
    prior = json.loads(prior_path.read_text())
    if prior['decoded_pixel_sha256'] != source_hash:
        raise RuntimeError('Source differs from frozen core original')
    record = {key: prior[key] for key in ('id', 'category', 'source_path', 'source_sha256',
              'decoded_pixel_sha256', 'size', 'icc_converted', 'roi_box', 'roi_reason')}
    record.update({'source_id': row['source_id'], 'split': 'train', 'source_kind': 'raw_baseline',
                   'raw_path': row['raw_path'], 'raw_sha256': row['raw_sha256'],
                   'icc_converted': profile, 'outputs': [], 'evidence_binding': proof})
    cached = ROOT / proof['scene_evidence_path']
    copied = folder / 'scene_evidence.json'
    shutil.copy2(cached, copied)
    if sha(copied) != proof['scene_evidence_sha256']:
        raise RuntimeError('Local cached evidence copy mismatch')
    record.update({'scene_evidence_path': str(copied.relative_to(HERE)),
                   'scene_evidence_sha256': sha(copied), 'scene_cache_key': proof['scene_cache_key']})
    original = copy.deepcopy(next(item for item in prior['outputs'] if item['route'] == 'original'))
    for field, key in (('native_path', 'file_sha256'), ('preview_path', 'preview_file_sha256'), ('crop_path', 'crop_file_sha256')):
        old, new = CORE / original[field], HERE / original[field]
        shutil.copy2(old, new)
        if sha(old) != sha(new):
            raise RuntimeError('Original control byte copy mismatch')
        original[key] = sha(new)
    original['reused_from_core'] = True
    record['outputs'].append(original)
    inference_start = time.perf_counter()
    wrapper_metadata, color_base, adjusted = correct(source, evidence=evidence)
    correct_seconds = time.perf_counter() - inference_start
    if color_base.shape != source.shape or color_base.dtype != np.uint8:
        raise RuntimeError('WB color_base geometry/format mismatch')
    color_hash = pixel_sha(color_base)
    adjusted_hash = pixel_sha(adjusted)
    if wrapper_metadata['color_base_sha256'] != color_hash or wrapper_metadata['output_sha256'] != adjusted_hash:
        raise RuntimeError('Correct returned endpoints disagree with their metadata')
    del adjusted
    wb = wrapper_metadata['white_balance']
    if not wb.get('applied') and not np.array_equal(color_base, source):
        raise RuntimeError('Skipped/fallback WB must retain exact source')
    zero_meta, zero = recompose(source, color_base, wrapper_metadata['tone_plan'], 0., 0.)
    if not np.array_equal(zero, source):
        raise RuntimeError('Recompose0/0 is not exact source')
    del zero
    color_meta, recomposed_color = recompose(source, color_base, wrapper_metadata['tone_plan'], 1., 0.)
    if not np.array_equal(recomposed_color, color_base):
        raise RuntimeError('Recompose1/0 is not exact pure color_base')
    del recomposed_color
    record.update({'wrapper_metadata': wrapper_metadata, 'wb_metadata': copy.deepcopy(wb),
                   'pure_color_pixel_sha256': color_hash,
                   'discarded_adjusted': {'persisted': False, 'displayed': False, 'counted_as_route': False,
                        'pixel_sha256_diagnostic_only': adjusted_hash,
                        'meaning': 'third correct return includes separate tone; wrapper output_sha256 refers here, not wb_only'},
                   'applied_coefficients_execution_dtype': 'float32' if wb.get('applied') else None,
                   'coefficients_dtype_basis': 'derived from frozen NumPy float32 wb_preview, prediction and lstsq inputs; JSON coefficient lists omit dtype; no repeated inference',
                   'identity_checks': {'recompose_0_0_exact_source': True, 'recompose_1_0_exact_color_base': True,
                        'skipped_or_fallback_exact_source': not wb.get('applied') or None,
                        'zero_metadata': zero_meta, 'pure_color_recompose_metadata': color_meta},
                   'source_stats': source_stats(source), 'change_stats': change_stats(source, color_base),
                   'wb_status': wb['status'], 'wb_reason': wb.get('reason')})
    record['outputs'].append(save_wb(pid, color_base, source, record['roi_box'],
        {'endpoint': 'second correct return: color_base only', 'color_strength': 1., 'lighting_strength': 0.,
         'wb_metadata': wb, 'pure_color_pixel_sha256': color_hash,
         'scene_cache_key': proof['scene_cache_key'], 'scene_evidence_sha256': proof['scene_evidence_sha256'],
         'adjusted_endpoint_discarded': True}, correct_seconds))
    byroute = {item['route']: item for item in record['outputs']}
    overview, detail = folder / 'wb.sheet.jpg', folder / 'wb.detail.jpg'
    make_sheet([(key, HERE / byroute[key]['preview_path']) for key in ROUTES], overview,
               title=pid + ' | original / WB-only; ' + str(wb.get('reason')))
    make_sheet([(key, HERE / byroute[key]['crop_path']) for key in ROUTES], detail,
               title=pid + ' | native512; WB-only, no tone/style')
    record['sheets'] = {'wb': {'overview': str(overview.relative_to(HERE)), 'detail': str(detail.relative_to(HERE)),
                              'overview_sha256': sha(overview), 'detail_sha256': sha(detail)}}
    if sha(base_path) != row['sha256'] or pixel_sha(source) != source_hash:
        raise RuntimeError('Source changed during WB')
    record['timing'] = {'correct_call_seconds_including_discarded_tone': correct_seconds,
                        'total_source_seconds': time.perf_counter() - started}
    write_json(path, record)
    print('DONE', pid, wb['status'], wb.get('reason'), 'changed', record['change_stats']['changed_pixels'], flush=True)
    return record


def init_worker():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run():
    verify_freeze()
    start = time.perf_counter()
    document = json.loads((HERE / 'source_candidates.json').read_text())
    rows = document['photos']
    if [row['id'] for row in rows] != list(IDS):
        raise RuntimeError('Frozen8source order mismatch')
    verify_training(document, rows)
    records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, initializer=init_worker,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(run_photo, row) for row in rows]
        for future in concurrent.futures.as_completed(futures):
            records.append(future.result())
            print('PROGRESS', len(records), '/8', flush=True)
    order = {identity: index for index, identity in enumerate(IDS)}
    records.sort(key=lambda record: order[record['id']])
    verify_freeze()
    receipt = {'status': 'WB_only_native_complete_independent_audit_visual_QA_pending', 'version': VERSION,
               'photo_count': len(records), 'native_output_count': len(records) * 2, 'new_native_output_count': len(records),
               'byte_exact_original_control_count': len(records), 'route_order': ROUTES, 'photos': records,
               'elapsed_seconds': time.perf_counter() - start, 'freeze_sha256': sha(HERE / 'freeze.json'),
               'all_frozen_files_unchanged': True,
               'wb_applied_count': sum(row['wb_metadata'].get('applied', False) for row in records),
               'pure_color_identity_count': sum(row['change_stats']['identity'] for row in records),
               'reason_counts': {reason: sum(row['wb_reason'] == reason for row in records)
                                for reason in sorted({row['wb_reason'] for row in records}, key=str)},
               'scope': 'exact8previous TRAIN RAW bases; unchanged bounded-WB color_base only, no tone/style chain; no-change is not repaired',
               'discarded_adjusted_outputs_saved': 0}
    write_json(HERE / 'run_receipt.json', receipt)
    print('COMPLETE16native', 'WBapplied', receipt['wb_applied_count'], 'exactidentity', receipt['pure_color_identity_count'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    try:
        freeze() if args.freeze else run()
    except Exception:
        directory = HERE / 'attempt_failures'; directory.mkdir(exist_ok=True)
        write_json(directory / (str(time.time_ns()) + '.json'),
                   {'traceback': traceback.format_exc(), 'outputs_preserved': True, 'argv': sys.argv,
                    'utc': datetime.now(timezone.utc).isoformat()})
        raise
