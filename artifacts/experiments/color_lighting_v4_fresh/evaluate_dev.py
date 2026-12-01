"""Serial fresh-development evaluator; production worker paths only; held-out refusal is mandatory."""
from __future__ import annotations

import argparse
import csv
import zipfile
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

MANIFEST = HERE / 'acquisition' / 'frozen_manifest.json'
LABELS = ('current_default', 'automatic_color_v2_1', 'color_lighting_v1')
EXPECTED = {'current_default': 'natural-adaptive-lut-v2',
            'automatic_color_v2_1': 'automatic-color-v2.1',
            'color_lighting_v1': 'color-lighting-candidate-v1'}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def file_versions():
    paths = [
        'app/streamlit_app.py', 'src/automatic_color.py', 'src/color_lighting_candidate.py', 'src/inference.py', 'src/adaptive_lut.py', 'src/photo_engine.py',
        'src/global_tone.py', 'src/lut_natural.py', 'src/white_balance.py',
        'src/scene_policy.py', 'src/photo_input.py', 'src/jpeg_inference.py',
        'src/jpeg_shadow_guard.py', 'src/lut_natural.py', 'src/photo_delivery.py',
        'data/external_models/deep_white_balance/manifest.json',
        'data/external_models/deep_white_balance/awb_fp32.onnx',
        'data/external_models/image_adaptive_3dlut/manifest.json',
        'data/external_models/image_adaptive_3dlut/pretrained_models/sRGB/classifier.pth',
        'data/external_models/image_adaptive_3dlut/pretrained_models/sRGB/LUTs.pth',
        'data/user_photo_diagnostics/scene-analysis-research-v1/mobileclip2_s0_image_fp32.onnx',
        'data/user_photo_diagnostics/scene-analysis-research-v1/text_embeddings.npy',
    ]
    out = {}
    required = {'data/external_models/deep_white_balance/manifest.json',
                'data/external_models/deep_white_balance/awb_fp32.onnx',
                'data/external_models/image_adaptive_3dlut/manifest.json',
                'data/external_models/image_adaptive_3dlut/pretrained_models/sRGB/classifier.pth',
                'data/external_models/image_adaptive_3dlut/pretrained_models/sRGB/LUTs.pth',
                'data/user_photo_diagnostics/scene-analysis-research-v1/mobileclip2_s0_image_fp32.onnx',
                'data/user_photo_diagnostics/scene-analysis-research-v1/text_embeddings.npy'}
    for name in dict.fromkeys(paths):
        p = ROOT / name
        if name in required and not p.is_file():
            raise FileNotFoundError(f'Required inference asset missing: {name}')
        out[name] = {'exists': p.is_file(), 'sha256': sha_file(p) if p.is_file() else None}
    try:
        import PIL, cv2, colour, onnxruntime, numpy
        out['runtime'] = {'python': sys.version, 'numpy': numpy.__version__, 'pillow': PIL.__version__,
                          'opencv': cv2.__version__, 'colour': colour.__version__,
                          'onnxruntime': onnxruntime.__version__,
                          'available_onnx_providers': onnxruntime.get_available_providers(),
                          'executed_route': 'CPUExecutionProvider according to production WB/RAW inference sessions'}
    except Exception as e:
        out['runtime_error'] = f'{type(e).__name__}: {e}'
    return out


def _entries(payload):
    if isinstance(payload, dict):
        entries = payload.get('photos', payload.get('images', payload.get('entries')))
    else:
        entries = payload
    if not isinstance(entries, list):
        raise ValueError('Manifest must contain a photos/images/entries list')
    return entries


def resolve_source(entry):
    value = entry.get('path') or entry.get('source') or entry.get('relative_path')
    if not isinstance(value, str):
        raise ValueError('Manifest entry lacks path/source/relative_path')
    p = Path(value)
    p = p.resolve() if p.is_absolute() else (ROOT / p).resolve()
    allowed_roots=[(ROOT/'data/color_lighting_fresh_v4/originals').resolve(),
                   (ROOT/'data/color_lighting_fresh_v4/alternate_indoor_backlight').resolve()]
    if not any(os.path.commonpath((str(folder),str(p))) == str(folder) for folder in allowed_roots):
        raise ValueError('Development source path must be inside a designated fresh-photo originals directory')
    return p


def dev_entries():
    payload = json.loads(MANIFEST.read_text(encoding='utf-8'))
    entries = _entries(payload)
    selected = []
    seen = set()
    for row in entries:
        split = str(row.get('split', row.get('partition', ''))).lower()
        if split in ('holdout', 'heldout', 'held-out', 'test', 'acceptance'):
            continue  # Do not open or stat held-out sources.
        if split not in ('dev', 'development', 'train-dev'):
            raise ValueError(f"Unrecognized split for manifest row {row.get('id', row.get('photo_id'))!r}")
        photo_id = row.get('id') or row.get('photo_id')
        if not isinstance(photo_id, str) or not photo_id or photo_id in seen:
            raise ValueError('Development ids must be nonempty and unique')
        seen.add(photo_id)
        path = resolve_source(row)
        digest = row.get('sha256') or row.get('source_sha256')
        if not path.is_file():
            raise FileNotFoundError(f'Development source missing: {photo_id}')
        actual = sha_file(path)
        if not isinstance(digest, str) or actual != digest:
            raise ValueError(f'Development source hash mismatch: {photo_id}')
        row = dict(row, id=photo_id, _path=str(path), _sha256=actual)
        selected.append(row)
    if len(selected) != 24:
        raise ValueError(f'Expected exactly 24 frozen development photos, found {len(selected)}')
    return selected


def colour_anchor_check():
    import colour
    cs=colour.models.RGB_COLOURSPACES['sRGB']
    encoded=np.array([[0,0,0],[1,1,1],[1,0,0],[0,1,0],[0,0,1]],dtype=np.float32)
    xyz=colour.RGB_to_XYZ(encoded,colourspace=cs,apply_cctf_decoding=True)
    expected=np.array([[0,0,0],[.9505,1,1.089],[.4124,.2126,.0193],
                       [.3576,.7152,.1192],[.1805,.0722,.9505]])
    if not np.allclose(xyz,expected,rtol=0,atol=1e-4):
        raise RuntimeError(f'Encoded-sRGB to D65 XYZ anchor check failed: {xyz.tolist()}')
    lab=colour.XYZ_to_Lab(xyz,illuminant=colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D65'])
    lab_expected=np.array([[0,0,0],[100,0,0],[53.2408,80.0925,67.2032],
                           [87.7347,-86.1827,83.1793],[32.2970,79.1875,-107.8602]])
    if not np.allclose(lab,lab_expected,rtol=0,atol=.03):
        raise RuntimeError(f'D65 Lab anchor check failed: {lab.tolist()}')
    return {'contract':'encoded sRGB decoded exactly once by colour.RGB_to_XYZ with sRGB colourspace; D65 Lab',
            'xyz_max_abs_error':float(np.abs(xyz-expected).max()),
            'lab_max_abs_error':float(np.abs(lab-lab_expected).max()),
            'anchors':['black','white','red','green','blue']}


def freeze_baseline(entries):
    dest = HERE / 'baseline_source_freeze.json'
    if dest.exists():
        old = json.loads(dest.read_text())
        expected = {r['id']: r['_sha256'] for r in entries}
        observed = {r['id']: r['sha256'] for r in old['development_sources']}
        if expected != observed:
            raise RuntimeError('Existing baseline freeze differs; never overwrite it')
        if old['production_source_and_model_hashes'] != file_versions():
            raise RuntimeError('Production source/model/runtime changed after baseline freeze; do not use this baseline')
        current_harness={name:sha_file(HERE/name) for name in ('PROTOCOL.md','evaluate_dev.py','prepare_dev_sources.py','build_gallery.py')}
        if old['harness_files'] != current_harness:
            amendments=sorted(HERE.glob('baseline_harness_amendment_*.json'))
            latest=json.loads(amendments[-1].read_text()) if amendments else None
            if latest and latest.get('current_harness_hashes')==current_harness:
                pass
            else:
                number=len(amendments)+1
                amendment_path=HERE/f'baseline_harness_amendment_{number:02d}.json'
                amendment={'supersedes_baseline_freeze_sha256':sha_file(dest),
                    'previous_harness_hashes':latest['current_harness_hashes'] if latest else old['harness_files'],
                    'current_harness_hashes':current_harness,
                    'previous_amendment_sha256':sha_file(amendments[-1]) if amendments else None,
                    'reason':'Supervisor-requested harness safeguards; source/model versions and candidate algorithms unchanged. The first amendment preceded all inference; this amendment records error-log and attribution hardening before the 24-photo continuation.',
                    'created_unix':time.time()}
                amendment_path.write_text(json.dumps(amendment,indent=2,sort_keys=True)+'\n')
        if sha_file(HERE/'source_snapshot.zip') != old['source_snapshot_archive_sha256']:
            raise RuntimeError('Frozen source archive hash mismatch')
        return old
    prior_manifest = ROOT / 'artifacts/experiments/color_lighting_v3/before_manifest.json'
    prior = json.loads(prior_manifest.read_text())
    snapshot = HERE / 'source_snapshot.zip'
    snapshot_manifest = HERE / 'source_snapshot_manifest.json'
    files = {}
    for name in prior:
        p = ROOT / name
        if not p.is_file():
            raise FileNotFoundError(f'Unable to freeze expected source file {name}')
        files[name] = sha_file(p)
    if len(files) != 75:
        raise RuntimeError(f'Expected the preserved 75-file source set, found {len(files)}')
    if snapshot.exists() or snapshot_manifest.exists():
        raise RuntimeError('Source snapshot already exists without baseline freeze; refusing overwrite')
    temp_snapshot=snapshot.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp_snapshot, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in sorted(files): archive.write(ROOT / name, name)
    temp_snapshot.replace(snapshot)
    snapshot_payload={'count':len(files),'files':files,'archive_sha256':sha_file(snapshot),
        'origin_manifest':'artifacts/experiments/color_lighting_v3/before_manifest.json'}
    temp_manifest=snapshot_manifest.with_suffix('.json.tmp')
    temp_manifest.write_text(json.dumps(snapshot_payload,indent=2,sort_keys=True)+'\n')
    temp_manifest.replace(snapshot_manifest)
    payload = {
        'schema_version': 1,
        'scope': 'source/runtime baseline before first fresh inference; dev split only',
        'manifest_sha256': sha_file(MANIFEST),
        'development_sources': [{'id': r['id'], 'path': str(Path(r['_path']).relative_to(ROOT)),
                                 'sha256': r['_sha256'], 'category': r.get('category')} for r in entries],
        'production_source_and_model_hashes': file_versions(),
        'source_snapshot_archive_sha256': sha_file(snapshot),
        'source_snapshot_manifest_sha256': sha_file(snapshot_manifest),
        'colour_anchor_checks':colour_anchor_check(),
        'harness_files': {name:sha_file(HERE/name) for name in ('PROTOCOL.md','evaluate_dev.py','prepare_dev_sources.py','build_gallery.py')},
        'created_unix': time.time(),
    }
    dest.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return payload


def lab_metrics(source, result):
    # Fixed-grid descriptive metrics; do not allocate full-resolution float/Lab images.
    # RGB_to_XYZ decodes encoded sRGB once using the explicit sRGB colourspace contract.
    import colour
    h, w = source.shape[:2]
    step = max(1, (max(h, w) + 511) // 512)
    a = source[::step, ::step].astype(np.float32) / 255.0
    b = result[::step, ::step].astype(np.float32) / 255.0
    cs = colour.models.RGB_COLOURSPACES['sRGB']
    xyz0 = colour.RGB_to_XYZ(a, colourspace=cs, apply_cctf_decoding=True)
    xyz1 = colour.RGB_to_XYZ(b, colourspace=cs, apply_cctf_decoding=True)
    illuminant = colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D65']
    lab0 = colour.XYZ_to_Lab(xyz0, illuminant=illuminant)
    lab1 = colour.XYZ_to_Lab(xyz1, illuminant=illuminant)
    delta = lab1 - lab0
    changed = np.any(source[::step, ::step] != result[::step, ::step], axis=-1)
    if not changed.any(): changed = np.ones(changed.shape, dtype=bool)
    c0 = np.hypot(lab0[..., 1], lab0[..., 2]); c1 = np.hypot(lab1[..., 1], lab1[..., 2])
    h0 = np.arctan2(lab0[..., 2], lab0[..., 1]); h1 = np.arctan2(lab1[..., 2], lab1[..., 1])
    dh = np.arctan2(np.sin(h1-h0), np.cos(h1-h0)) * 180 / np.pi
    # Hue is undefined near neutral; report it only where both colors have C* >= 5.
    hue_valid = changed & (c0 >= 5) & (c1 >= 5)
    def qs(a, mask=changed):
        if not mask.any(): return {'q10':None,'q50':None,'q90':None}
        return {f'q{q}': float(v) for q,v in zip((10,50,90),np.percentile(a[mask],(10,50,90)))}
    luma = np.array([.2126,.7152,.0722],dtype=np.float32)
    lin0 = np.where(a <= .04045, a/12.92, ((a+.055)/1.055)**2.4)
    lin1 = np.where(b <= .04045, b/12.92, ((b+.055)/1.055)**2.4)
    return {'sample_method':f'deterministic stride {step} on both axes; max edge <=512',
            'sampled_pixel_count':int(a.shape[0]*a.shape[1]),
            'sampled_changed_pixel_count':int(changed.sum()),
            'delta_L_star_sampled_changed_pixels':qs(delta[...,0]),
            'delta_chroma_c_star_sampled_changed_pixels':qs(c1-c0),
            'delta_hue_degrees_sampled_changed_pixels_Cstar_ge_5':qs(dh,hue_valid),
            'delta_linear_srgb_luma_sampled_changed_pixels':qs((lin1-lin0)@luma),
            'hue_defined_sample_count':int(hue_valid.sum())}


def array_sha(rgb):
    return hashlib.sha256(memoryview(np.ascontiguousarray(rgb))).hexdigest()


def endpoints(source, result):
    b = np.all(result == 0, axis=-1) & ~np.all(source == 0, axis=-1)
    f = np.any(result == 255, axis=-1) & ~np.any(source == 255, axis=-1)
    return {'new_black_pixel_positions': int(b.sum()),
            'new_full_pixel_positions': int(f.sum()),
            'new_full_channel_values': int(((result == 255) & (source != 255)).sum()),
            'source_black_pixel_positions': int(np.all(source == 0, axis=-1).sum()),
            'result_black_pixel_positions': int(np.all(result == 0, axis=-1).sum()),
            'source_full_pixel_positions': int(np.any(source == 255, axis=-1).sum()),
            'result_full_pixel_positions': int(np.any(result == 255, axis=-1).sum())}


def write_png(path, rgb):
    from src.photo_engine import encode_png
    data=encode_png(rgb)
    path.write_bytes(data)
    with Image.open(path) as im: decoded=np.asarray(im).copy()
    # PNG chunk walk: require the production encoder's explicit sRGB rendering intent.
    pos=8; srgb=None
    while pos < len(data):
        n=int.from_bytes(data[pos:pos+4],'big'); typ=data[pos+4:pos+8]; chunk=data[pos+8:pos+8+n]
        if typ==b'sRGB': srgb=chunk
        pos += 12+n
    return {'png_sha256':sha_bytes(data),'png_decode_exact':bool(np.array_equal(decoded,rgb)),
            'production_encoder_srgb_chunk':srgb==b'\x00','png_srgb_intent':srgb[0] if srgb else None}


def make_sheets(photo_id, source, outputs, outdir, private):
    eng = outdir / 'engineering' / photo_id
    blind = outdir / 'blind_review' / photo_id
    eng.mkdir(parents=True, exist_ok=True); blind.mkdir(parents=True, exist_ok=True)
    max_edge = 520
    def thumb(arr):
        im = Image.fromarray(arr, 'RGB'); im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS); return im
    cols = [('original', source)] + [(k, outputs[k]) for k in LABELS]
    cell_w = max(260, max(thumb(a).width for _, a in cols))
    cell_h = max(220, max(thumb(a).height for _, a in cols))
    canvas = Image.new('RGB', (cell_w*len(cols), cell_h+30), 'white'); draw = ImageDraw.Draw(canvas)
    for i, (name, arr) in enumerate(cols):
        draw.text((i*cell_w+8, 6), name, fill='black')
        im = thumb(arr); canvas.paste(im, (i*cell_w+(cell_w-im.width)//2, 30+(cell_h-im.height)//2))
    canvas.save(eng / 'labeled_overview.jpg', quality=93, subsampling=0)
    permutation = [private[chr(ord('A')+i)] for i in range(4)]
    blank = Image.new('RGB', (cell_w*4, cell_h+30), 'white'); d = ImageDraw.Draw(blank)
    for i, label in enumerate(permutation):
        col = chr(ord('A')+i)
        d.text((i*cell_w+8, 6), col, fill='black')
        im = thumb(source if label == 'original' else outputs[label]); blank.paste(im, (i*cell_w+(cell_w-im.width)//2, 30+(cell_h-im.height)//2))
    blank.save(blind / 'blind_ABCD.jpg', quality=93, subsampling=0)
    h, w = source.shape[:2]; side = min(256, h, w); left=(w-side)//2; top=(h-side)//2
    cropbox=[left,top,left+side,top+side]
    crops=[]
    for label, pixels in [('original',source)]+[(k,outputs[k]) for k in LABELS]:
        im=Image.fromarray(pixels[top:top+side,left:left+side], 'RGB')
        im.save(eng / f'{label}_center100.png')
        crops.append((label, im))
    crop_canvas=Image.new('RGB',(side*4,side+28),'white'); cd=ImageDraw.Draw(crop_canvas)
    for i,(label,im) in enumerate(crops):
        cd.text((i*side+4,4),label,fill='black'); crop_canvas.paste(im,(i*side,28))
    crop_canvas.save(eng / 'center_crops100.png')
    return {'crop_box_xyxy': cropbox, 'blind_sheet': str((blind/'blind_ABCD.jpg').relative_to(outdir)),
            'engineering_overview': str((eng/'labeled_overview.jpg').relative_to(outdir)),
            'center_crop_sheet': str((eng/'center_crops100.png').relative_to(outdir))}


def process_one(row, private_mapping):
    from app.streamlit_app import run_job
    path=Path(row['_path']); raw=path.read_bytes(); original_hash=sha_bytes(raw)
    suffix=path.suffix.lower()
    routes={
        'current_default': {'color': True},
        'automatic_color_v2_1': {'color': True, 'scene_aware': True},
        'color_lighting_v1': {'color': True, 'lighting': True},
    }
    outputs={}; records={}; source=None; start_all=time.perf_counter()
    attribution={k:row.get(k) for k in ('artist_attribution','commons_file_title','page_url','file_url','license_code','license_short','license_url','attribution_required')}
    for label in LABELS:
        start=time.perf_counter()
        try:
            metadata, pixels = run_job(raw, suffix=suffix, **routes[label])
        except Exception as error:
            folder=HERE/'engineering'/row['id']; folder.mkdir(parents=True,exist_ok=True)
            failure={'id':row['id'],'split':'development','source_sha256':original_hash,
                'route':label,'route_arguments':routes[label],
                'error_type':type(error).__name__,'error_message':str(error)[:1000],
                'completed_routes':{k:{'processing_version':v.get('processing_version'),
                    'output_rgb_sha256':v.get('output_rgb_sha256'),
                    'png_sha256':v.get('png_sha256')} for k,v in records.items()},
                'preserved_route_artifacts':[str((folder/f'{k}.png').relative_to(HERE)) for k in records],
                'run_log':'smoke_baseline.log or baseline_run.log; preserve without truncation',
                'created_unix':time.time()}
            failure_path=folder/'error.json'; temp=failure_path.with_suffix('.json.tmp')
            temp.write_text(json.dumps(failure,indent=2,sort_keys=True)+'\n'); temp.replace(failure_path)
            raise
        worker_seconds=time.perf_counter()-start
        if metadata.get('status') == 'fallback':
            raise RuntimeError(f'{label} production worker returned fallback: {metadata.get("error", "unspecified")}')
        child_peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        image_map=pixels
        src=image_map['original']; adjusted=image_map['adjusted']
        if source is None: source=src.copy()
        if not np.array_equal(source,src): raise AssertionError('Worker decode differs between routes')
        expected=EXPECTED[label]
        version=(metadata.get('automatic_color',{}).get('version') if label=='automatic_color_v2_1'
                 else metadata.get('processing_version'))
        if version != expected:
            raise AssertionError(f'{label} returned version {version!r}, expected {expected!r}')
        if adjusted.dtype != np.uint8 or adjusted.shape != source.shape:
            raise AssertionError('Production worker did not return native-size uint8 RGB')
        outputs[label]=adjusted
        output_path=HERE/'engineering'/row['id']/f'{label}.png'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        png_started=time.perf_counter()
        png=write_png(output_path,adjusted)
        png_seconds=time.perf_counter()-png_started
        ep=endpoints(source,adjusted)
        record={'route':routes[label], 'processing_version':version,
                'input_file_sha256':original_hash,'input_size_bytes':len(raw),
                'native_size':[int(source.shape[1]),int(source.shape[0])],
                'input_dtype':str(source.dtype), 'input_rgb_sha256':array_sha(source),
                'output_rgb_sha256':array_sha(adjusted), **ep, **png,
                'exact_source_identity':bool(np.array_equal(source,adjusted)),
                'changed_pixel_fraction':float(np.any(source!=adjusted,axis=-1).mean()),
                'channel_delta_abs_codes': {f'q{q}':float(v) for q,v in zip((10,50,90),np.percentile(np.abs(adjusted.astype(np.int16)-source.astype(np.int16)),(10,50,90)))},
                'lab_hue_chroma_luma_descriptive_changes':lab_metrics(source,adjusted),
                'source_attribution': {'id':row['id'],'category':row.get('category'),'split':'development', 'source_path':str(path.relative_to(ROOT)), **attribution},
                'wb_gate_metadata': {'white_balance':metadata.get('white_balance'),
                    'automatic_color':metadata.get('automatic_color'),
                    'scene_policy':metadata.get('scene_policy')},
                'tone_plan_summary': {k:metadata.get('tone_plan',{}).get(k) for k in ('suggestion','reasons','controls','scene_evidence')},
                'worker_metadata':metadata,
                'worker_call_wall_seconds':worker_seconds,
                'png_encode_and_write_seconds':png_seconds,
                'harness_process_peak_rss_high_water_bytes_cumulative':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform!='darwin' else 1)),
                'child_process_peak_rss_high_water_bytes_cumulative':int(child_peak * (1024 if sys.platform!='darwin' else 1)),
                'memory_scope':'OS resource high-water marks, cumulative across serial route calls; not isolated per-route working set'}
        records[label]=record
        del pixels
    if sha_file(path)!=original_hash: raise AssertionError('Acquisition source changed during processing')
    viz=make_sheets(row['id'],source,outputs,HERE,private_mapping)
    return {'id':row['id'], 'category':row.get('category'), 'split':'development',
            'source_path':str(path.relative_to(ROOT)), 'source_sha256':original_hash,
            'source_attribution':attribution,
            'native_size':[int(source.shape[1]),int(source.shape[0])],
            'native_original_png':write_png(HERE/'engineering'/row['id']/'original.png',source),
            'source_metrics_and_outputs':records, 'visuals':{k:v for k,v in viz.items() if k!='private_mapping'},
            'total_wall_seconds':time.perf_counter()-start_all}


def main():
    gate = HERE / 'source_review' / 'parent_review.csv'
    if not gate.is_file():
        raise RuntimeError('Baseline inference is gated on parent source-only review: source_review/parent_review.csv is missing')
    review_hash=sha_file(gate)
    review_freeze=HERE/'source_review'/'parent_review.sha256'
    if review_freeze.exists() and review_freeze.read_text().strip()!=review_hash:
        raise RuntimeError('Parent source review changed after its first inference freeze')
    if not review_freeze.exists(): review_freeze.write_text(review_hash+'\n')
    review_rows = list(csv.DictReader(gate.open(encoding='utf-8', newline='')))
    allowed_review = {'already good', 'needs improvement', 'intentional', 'uncertain'}
    if len(review_rows) != 24 or any(r.get('original_assessment') not in allowed_review for r in review_rows):
        raise RuntimeError('Parent source-only review must classify all 24 development photos before inference')
    if len({r.get('photo_id') for r in review_rows}) != 24:
        raise RuntimeError('Parent source-only review ids must be unique')
    if not MANIFEST.is_file():
        raise FileNotFoundError(f'Acquisition is not ready: {MANIFEST}')
    entries=dev_entries()
    freeze_baseline(entries)
    out=HERE/'engineering'; out.mkdir(exist_ok=True)
    key_path=out/'private_label_map.json'
    if key_path.exists():
        key=json.loads(key_path.read_text())
        maps=key['mapping_by_photo']
        if set(maps)!= {r['id'] for r in entries}: raise RuntimeError('Private mapping does not match frozen source ids')
    else:
        seed=int.from_bytes(os.urandom(16),'big'); rng=random.Random(seed); maps={}
        for row in entries:
            order=['original']+list(LABELS); rng.shuffle(order)
            maps[row['id']]={chr(ord('A')+i):name for i,name in enumerate(order)}
        key={'notice':'Private blind mapping. Do not inspect until blind review is complete.',
             'random_seed':seed,'mapping_by_photo':maps}
        temp_key=key_path.with_suffix('.json.tmp')
        temp_key.write_text(json.dumps(key,indent=2,sort_keys=True)+'\n')
        temp_key.replace(key_path)
        try: key_path.chmod(0o600)
        except OSError: pass
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-first',action='store_true',help='Process only the first fixed development source after the source-review gate')
    args=parser.parse_args()
    selected=entries[:1] if args.smoke_first else entries
    for index,row in enumerate(selected,1):
        row_file=out/f"{row['id']}.json"
        failure_receipt=HERE/'engineering'/row['id']/'error.json'
        if failure_receipt.exists(): raise RuntimeError(f'Existing failure receipt for {row["id"]}; preserve and report before retry')
        if row_file.exists():
            saved=json.loads(row_file.read_text())
            if saved.get('source_sha256')!=row['_sha256']:
                raise RuntimeError(f'Existing result row source mismatch: {row["id"]}')
            produced=saved.get('source_metrics_and_outputs',{})
            if set(produced)!=set(LABELS): raise RuntimeError('Existing smoke/result row is incomplete')
            for label,version in EXPECTED.items():
                info=produced[label]
                if info.get('processing_version')!=version:
                    raise RuntimeError(f'Existing result route/version mismatch for {row["id"]}/{label}')
                output_file=HERE/'engineering'/row['id']/f'{label}.png'
                if not output_file.is_file() or sha_file(output_file)!=info.get('png_sha256'):
                    raise RuntimeError(f'Existing result PNG mismatch for {row["id"]}/{label}')
            continue
        print(f'[{index}/24] processing development source {row["id"]}', flush=True)
        try:
            record=process_one(row,maps[row['id']])
        except Exception as error:
            if not failure_receipt.exists():
                folder=HERE/'engineering'/row['id']; folder.mkdir(parents=True,exist_ok=True)
                failure={'id':row['id'],'split':'development','source_sha256':row['_sha256'],
                    'route':'postprocessing_or_contract_validation',
                    'error_type':type(error).__name__,'error_message':str(error)[:1000],
                    'preserved_artifacts':[str(p.relative_to(HERE)) for p in sorted(folder.glob('*.png'))],
                    'run_log':'baseline_run.log; preserve without truncation',
                    'created_unix':time.time()}
                temp_failure=failure_receipt.with_suffix('.json.tmp')
                temp_failure.write_text(json.dumps(failure,indent=2,sort_keys=True)+'\n')
                temp_failure.replace(failure_receipt)
            raise
        temp=row_file.with_suffix('.json.tmp')
        temp.write_text(json.dumps(record,sort_keys=True,allow_nan=False,indent=2)+'\n')
        temp.replace(row_file)
        print(f'COMPLETE {index}/{len(entries)} {row["id"]} wall_seconds={record["total_wall_seconds"]:.3f}',flush=True)
    if args.smoke_first:
        print(f'SMOKE COMPLETE: first fixed development source {selected[0]["id"]}; inspect its receipt before full 24-photo run.',flush=True)
        return
    records=[json.loads((out/f"{row['id']}.json").read_text()) for row in entries]
    records_path=out/'records.jsonl'
    records_path.write_text(''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in records))
    review_rows = list(csv.DictReader(gate.open(encoding='utf-8', newline='')))
    reviewed = {r['photo_id']: r['original_assessment'] for r in review_rows}
    original_audit=json.loads((HERE/'source_review'/'parent_original_assessment.json').read_text())
    summary={'scope':'24 newly acquired development photos only', 'count':len(records),
             'original_assessment_by_parent':reviewed,
             'parent_original_review_sha256':review_hash,
             'parent_original_assessment_audit_sha256':sha_file(HERE/'source_review'/'parent_original_assessment.json'),
             'monochrome_negative_control':original_audit.get('monochrome_negative_control'),
             'route_versions':EXPECTED, 'records':'engineering/records.jsonl',
             'mapping_file':'engineering/private_label_map.json',
             'heldout_processed':False,
             'warning':'Changes and unchanged outputs are not quality judgments; no tuning or acceptance score computed.'}
    p=HERE/'engineering'/'run_summary.json'
    p.write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print('DONE',json.dumps(summary,sort_keys=True),flush=True)


if __name__=='__main__':
    main()
