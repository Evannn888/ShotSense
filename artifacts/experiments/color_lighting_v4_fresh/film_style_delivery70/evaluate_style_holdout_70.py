"""One-time held-out style evaluation, hard-gated by frozen code and source review.

This file must be finalized and included in the candidate freeze before any
held-out source-review or inference authorization is issued. It does not run on
import and has no permissive default mode.
"""
from __future__ import annotations

import csv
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

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
OUT = HERE / 'heldout_run'
MANIFEST = HERE.parent / 'acquisition' / 'frozen_manifest.json'
FREEZE = HERE / 'delivery70_freeze.json'
AUTH = HERE / 'heldout_inference_authorization.json'
REVIEW_DIR = HERE / 'heldout_source_review'
REVIEW_FREEZE = REVIEW_DIR / 'source_review_freeze.json'
REVIEW_CSV = REVIEW_DIR / 'parent_review_template.csv'
PARENT_100_FREEZE = HERE.parent / 'film_style_v2' / 'candidate_freeze.json'
BASELINE = HERE.parent / 'baseline_source_freeze.json'
EQUIVALENCE = HERE.parent / 'film_style_v2' / 'current_default_equivalence_dev.json'
DOSE_RECEIPT = HERE.parent / 'film_style_v2' / 'dose70_dev' / 'dose70_validation.json'
DECISION = HERE.parent / 'film_style_v2' / 'dose70_root_decision.json'
PARENT_100_REVIEW = HERE.parent / 'film_style_v2' / 'PARENT_DEV_REVIEW_100.json'
STYLE_STRENGTH = 0.7
TECHNICAL_STRENGTH = 0.0
EXPECTED_MANIFEST_SHA256 = '55e1f952b7dec54928e8132f494ea33ce70b8066ae875d09fa4555c72c5b5272'
STYLE_PRESETS = ('warm_film', 'clean_film', 'teal_orange')
LABELS = ('original', 'current_default') + STYLE_PRESETS
CATEGORY_ORDER = ('portrait_skin', 'indoor_mixedlight', 'backlight_highcontrast',
                  'landscape_flatlight', 'sunset_warmintent', 'night_dimintent')
REVIEW_VALUES = {'already good', 'needs improvement', 'intentional', 'uncertain'}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sha_rgb(rgb: np.ndarray) -> str:
    return sha_bytes(np.ascontiguousarray(rgb).tobytes())


def jsonable(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, 'to_dict'):
        return jsonable(value.to_dict())
    if hasattr(value, '__dict__'):
        return jsonable(vars(value))
    return repr(value)


def has_srgb_chunk(data: bytes) -> bool:
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        return False
    pos = 8
    while pos + 12 <= len(data):
        size = int.from_bytes(data[pos:pos + 4], 'big')
        kind = data[pos + 4:pos + 8]
        end = pos + 12 + size
        if end > len(data):
            return False
        if kind == b'sRGB':
            return size == 1 and data[pos + 8] == 0
        if kind == b'IEND':
            return False
        pos = end
    return False


def endpoint_counts(source: np.ndarray, output: np.ndarray) -> dict:
    new_black = np.all(output == 0, axis=-1) & ~np.all(source == 0, axis=-1)
    new_full = np.any(output == 255, axis=-1) & ~np.any(source == 255, axis=-1)
    new_full_channels = (output == 255) & (source != 255)
    return {'new_black_pixel_positions': int(new_black.sum()),
            'new_full_pixel_positions': int(new_full.sum()),
            'new_full_channel_values': int(new_full_channels.sum()),
            'source_black_pixel_positions': int(np.all(source == 0, axis=-1).sum()),
            'result_black_pixel_positions': int(np.all(output == 0, axis=-1).sum()),
            'source_full_pixel_positions': int(np.any(source == 255, axis=-1).sum()),
            'result_full_pixel_positions': int(np.any(output == 255, axis=-1).sum())}


def read_gates():
    # Validate every non-image gate before reading the manifest or resolving a
    # held-out path. A missing/mismatched gate is a hard stop with no peek.
    required = (FREEZE, AUTH, REVIEW_FREEZE, REVIEW_CSV)
    if not all(p.is_file() for p in required):
        raise RuntimeError('Missing final freeze, inference authorization, or completed source-review evidence; held-out files unopened')
    freeze_hash = sha_file(FREEZE)
    freeze = json.loads(FREEZE.read_text(encoding='utf-8'))
    authorization = json.loads(AUTH.read_text(encoding='utf-8'))
    review_freeze = json.loads(REVIEW_FREEZE.read_text(encoding='utf-8'))
    if freeze.get('candidate', {}).get('version') != 'film-style-v2' or freeze.get('style_strength') != STYLE_STRENGTH or freeze.get('technical_strength') != TECHNICAL_STRENGTH:
        raise RuntimeError('Held-out evaluation requires the frozen film-style-v2 70%/0% delivery')
    frozen_files = freeze.get('frozen_evaluation_files', {})
    expected_files = {
        'artifacts/experiments/color_lighting_v4_fresh/film_style_delivery70/evaluate_style_holdout_70.py': Path(__file__).resolve(),
        'artifacts/experiments/color_lighting_v4_fresh/film_style_delivery70/prepare_holdout_sources_70.py': HERE / 'prepare_holdout_sources_70.py',
        'artifacts/experiments/color_lighting_v4_fresh/film_style_delivery70/build_delivery70_gallery.py': HERE / 'build_delivery70_gallery.py',
        'artifacts/experiments/color_lighting_v4_fresh/film_style_delivery70/build_delivery70_freeze.py': HERE / 'build_delivery70_freeze.py',
    }
    if any(rel not in frozen_files or not path.is_file() or frozen_files[rel] != sha_file(path)
           for rel, path in expected_files.items()):
        raise RuntimeError('Evaluation/held-out-review code differs from the candidate freeze')
    candidate = freeze.get('candidate', {})
    if candidate.get('core_sha256') != sha_file(ROOT / 'src/film_style.py'):
        raise RuntimeError('Film-style pixel core differs from the candidate freeze')
    if freeze.get('parent_100_candidate_freeze_sha256') != sha_file(PARENT_100_FREEZE):
        raise RuntimeError('Parent 100% development candidate freeze changed')
    for rel, digest in candidate.get('render_decode_helper_sha256', {}).items():
        if not (ROOT / rel).is_file() or sha_file(ROOT / rel) != digest:
            raise RuntimeError(f'Production render/decode helper differs from freeze: {rel}')
    if candidate.get('focused_contract_test_sha256') != sha_file(ROOT / 'tests/test_film_style.py'):
        raise RuntimeError('Focused style contract tests differ from candidate freeze')
    v2 = HERE.parent / 'film_style_v2'
    if (candidate.get('focused_contract_test_receipt_sha256') != sha_file(v2 / 'test_receipt.xml')
            or candidate.get('gamut_ramp_audit_receipt_sha256') != sha_file(v2 / 'color_patch_hue_check.json')):
        raise RuntimeError('Focused contract/ramp audit receipts differ from candidate freeze')
    if not BASELINE.is_file() or sha_file(BASELINE) != freeze.get('baseline_source_freeze_sha256'):
        raise RuntimeError('Natural baseline source/model freeze changed')
    baseline = json.loads(BASELINE.read_text(encoding='utf-8'))
    hashes = baseline.get('production_source_and_model_hashes', {})
    current_default_files = (
        'src/lut_natural.py', 'src/adaptive_lut.py', 'src/photo_input.py',
        'src/jpeg_inference.py', 'src/inference.py', 'src/photo_engine.py',
        'data/external_models/image_adaptive_3dlut/manifest.json',
        'data/external_models/image_adaptive_3dlut/pretrained_models/sRGB/classifier.pth',
        'data/external_models/image_adaptive_3dlut/pretrained_models/sRGB/LUTs.pth',
    )
    for rel in current_default_files:
        expected = hashes.get(rel, {}).get('sha256')
        p = ROOT / rel
        if not p.is_file() or not expected or sha_file(p) != expected:
            raise RuntimeError(f'Current-default source/model differs from frozen baseline: {rel}')
    if (not EQUIVALENCE.is_file()
            or sha_file(EQUIVALENCE) != freeze.get('current_default_equivalence_dev_sha256')):
        raise RuntimeError('Current-default exact-pixel equivalence receipt differs from the candidate freeze')
    equivalence = json.loads(EQUIVALENCE.read_text(encoding='utf-8'))
    if equivalence.get('pixelwise_exact_match') is not True or equivalence.get('processing_version') != 'natural-adaptive-lut-v2':
        raise RuntimeError('Current-default development equivalence check did not pass')
    if sha_file(DOSE_RECEIPT) != freeze.get('dose70_dev_validation_sha256'):
        raise RuntimeError('Style-strength calibration evidence differs from the delivery freeze')
    if sha_file(DECISION) != freeze.get('root_delivery_decision_sha256'):
        raise RuntimeError('Root 70% delivery decision differs from the delivery freeze')
    if sha_file(PARENT_100_REVIEW) != freeze.get('parent_100_review_receipt_sha256'):
        raise RuntimeError('Root 100% development review receipt differs from the delivery freeze')
    for field, relative in (('app_sha256', 'app/streamlit_app.py'),
                            ('ui_test_sha256', 'tests/test_photo_delivery_stage.py')):
        if sha_file(ROOT / relative) != freeze.get(field):
            raise RuntimeError(f'Frozen app/UI test changed: {relative}')
    if authorization.get('authorized_for_heldout_inference') is not True:
        raise RuntimeError('Root has not authorized held-out inference')
    if authorization.get('candidate_freeze_sha256') != freeze_hash:
        raise RuntimeError('Inference authorization does not bind the exact candidate freeze')
    if review_freeze.get('candidate_freeze_sha256') != freeze_hash:
        raise RuntimeError('Original-only source review was not performed against this candidate freeze')
    if review_freeze.get('manifest_sha256') != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError('Source-review receipt is for a different acquisition manifest')
    if authorization.get('source_review_freeze_sha256') != sha_file(REVIEW_FREEZE):
        raise RuntimeError('Inference authorization does not bind the exact completed source-review receipt')
    if authorization.get('source_review_csv_sha256') != sha_file(REVIEW_CSV):
        raise RuntimeError('Inference authorization does not bind the exact reviewed source-label file')
    frozen_sources = review_freeze.get('sources', [])
    review_ids = {row.get('id') for row in frozen_sources}
    if review_freeze.get('count') != 24 or len(frozen_sources) != 24 or len(review_ids) != 24:
        raise RuntimeError('Source-only review receipt does not cover all 24 held-out photos')
    with REVIEW_CSV.open(encoding='utf-8-sig', newline='') as stream:
        reviewed = list(csv.DictReader(stream))
    if len(reviewed) != 24 or {r.get('photo_id') for r in reviewed} != review_ids:
        raise RuntimeError('Completed source review must contain each held-out ID exactly once')
    if any(not r.get('source_eligibility', '').strip()
           or not r.get('subject_type', '').strip()
           or not r.get('color_or_grayscale', '').strip() for r in reviewed):
        raise RuntimeError('Source review has incomplete eligibility, subject, or color/grayscale fields')
    if authorization.get('source_review_freeze_sha256') != sha_file(REVIEW_FREEZE):
        raise RuntimeError('Inference authorization does not bind the exact completed source-review receipt')
    if sha_file(MANIFEST) != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError('Frozen acquisition manifest has changed')
    if OUT.exists():
        raise RuntimeError('Held-out output directory already exists; repeat inference is prohibited')
    return freeze_hash, review_freeze, {r['photo_id']: r for r in reviewed}


def heldout_rows():
    payload = json.loads(MANIFEST.read_text(encoding='utf-8'))
    rows = payload.get('photos', payload.get('images', payload.get('entries')))
    if not isinstance(rows, list):
        raise RuntimeError('Frozen manifest has no photo rows')
    result = []
    seen = set()
    for row in rows:
        split = str(row.get('split', row.get('partition', ''))).lower()
        if split in ('holdout', 'heldout', 'held-out', 'test', 'acceptance'):
            photo_id = row.get('id') or row.get('photo_id')
            if not isinstance(photo_id, str) or not photo_id or photo_id in seen:
                raise RuntimeError('Held-out IDs must be unique and nonempty')
            seen.add(photo_id)
            result.append(dict(row, id=photo_id))
        elif split not in ('dev', 'development', 'train-dev'):
            raise RuntimeError('Unexpected split in frozen manifest')
    if len(result) != 24:
        raise RuntimeError(f'Expected 24 held-out rows, found {len(result)}')
    return result


def source_path(row) -> Path:
    value = row.get('path') or row.get('local_path') or row.get('source')
    if not isinstance(value, str):
        raise ValueError('Held-out source has no path')
    p = Path(value)
    p = p.resolve() if p.is_absolute() else (ROOT / p).resolve()
    allowed = ((ROOT / 'data/color_lighting_fresh_v4/originals').resolve(),
               (ROOT / 'data/color_lighting_fresh_v4/alternate_indoor_backlight').resolve())
    if not any(os.path.commonpath((str(parent), str(p))) == str(parent) for parent in allowed):
        raise ValueError('Held-out source escaped the designated data roots')
    return p


def write_png(path: Path, pixels: np.ndarray) -> dict:
    from src.photo_engine import encode_png
    data = encode_png(pixels)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    from src.photo_input import decode_photo
    decoded, _ = decode_photo(path)
    return {'png_sha256': sha_bytes(data), 'decoded_rgb_sha256': sha_rgb(decoded),
            'png_decode_exact': bool(np.array_equal(decoded, pixels)),
            'production_srgb_chunk': has_srgb_chunk(data)}


def review_images(photo_id, arrays, category, assessment, mapping):
    out = OUT / 'engineering' / photo_id
    out.mkdir(parents=True, exist_ok=True)
    max_edge = 520
    def thumb(a):
        im = Image.fromarray(a, 'RGB')
        im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        return im
    thumbs = {label: thumb(pixels) for label, pixels in arrays.items()}
    cw = max(240, max(im.width for im in thumbs.values()))
    ch = max(210, max(im.height for im in thumbs.values()))
    labeled = Image.new('RGB', (cw * len(LABELS), ch + 44), 'white')
    draw = ImageDraw.Draw(labeled)
    for i, label in enumerate(LABELS):
        draw.text((i * cw + 6, 5), label, fill='black')
        draw.text((i * cw + 6, 22), f'{category} · source: {assessment}', fill='black')
        im = thumbs[label]
        labeled.paste(im, (i * cw + (cw - im.width) // 2, 44 + (ch - im.height) // 2))
    labeled_path = out / 'labeled_overview.jpg'
    labeled.save(labeled_path, quality=94, subsampling=0)
    key_order = [mapping[chr(65 + i)] for i in range(len(LABELS))]
    blind = Image.new('RGB', (cw * len(LABELS), ch + 30), 'white')
    d = ImageDraw.Draw(blind)
    for i, label in enumerate(key_order):
        d.text((i * cw + 6, 6), chr(65 + i), fill='black')
        im = thumbs[label]
        blind.paste(im, (i * cw + (cw - im.width) // 2, 30 + (ch - im.height) // 2))
    blind_path = OUT / 'blind_review' / photo_id / 'blind_ABCDE.jpg'
    blind_path.parent.mkdir(parents=True, exist_ok=True)
    blind.save(blind_path, quality=94, subsampling=0)
    source = arrays['original']
    h, w = source.shape[:2]
    side = min(256, h, w)
    left, top = (w - side) // 2, (h - side) // 2
    crop = Image.new('RGB', (side * len(LABELS), side + 24), 'white')
    for i, label in enumerate(LABELS):
        crop.paste(Image.fromarray(arrays[label][top:top + side, left:left + side], 'RGB'), (i * side, 24))
        ImageDraw.Draw(crop).text((i * side + 3, 3), label, fill='black')
    crop_path = out / 'center_crops100.png'
    crop.save(crop_path)
    return {'labeled_overview': str(labeled_path.relative_to(OUT)),
            'blind_sheet': str(blind_path.relative_to(OUT)),
            'native_center_crop_sheet': str(crop_path.relative_to(OUT)),
            'crop_box_xyxy': [left, top, left + side, top + side]}


def main():
    freeze_hash, review_freeze, reviews = read_gates()
    rows = heldout_rows()
    # Map is created only after every authorization and source-review gate passes.
    map_path = OUT / 'engineering' / 'private_label_map.json'
    OUT.mkdir(parents=True, exist_ok=False)
    map_path.parent.mkdir(parents=True)
    rng = random.SystemRandom()
    mapping = {}
    for row in rows:
        labels = list(LABELS)
        rng.shuffle(labels)
        mapping[row['id']] = {chr(65 + i): label for i, label in enumerate(labels)}
    tmp = map_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps({'notice': 'Private held-out mapping; read only after all reviews are recorded.',
                               'mapping_by_photo': mapping}, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    tmp.replace(map_path)
    try:
        map_path.chmod(0o600)
    except OSError:
        pass

    import src.film_style as film_style
    if film_style.VERSION != 'film-style-v2' or tuple(film_style.PRESETS) != STYLE_PRESETS:
        raise RuntimeError('Loaded candidate API differs from the authorized v2 freeze')
    from src.photo_input import decode_photo
    from src.lut_natural import process_jpeg, VERSION as DEFAULT_VERSION
    from src.photo_engine import encode_png
    if DEFAULT_VERSION != 'natural-adaptive-lut-v2':
        raise RuntimeError(f'Unexpected current-default implementation: {DEFAULT_VERSION}')

    case_ids, cases = [], {}
    for row in rows:
        photo_id = row['id']
        case_dir = OUT / 'engineering' / photo_id
        case_dir.mkdir(parents=True, exist_ok=True)
        error_path = case_dir / 'error.json'
        try:
            path = source_path(row)
            source_hash = sha_file(path)
            expected = row.get('sha256') or row.get('source_sha256')
            frozen_source_row = next((r for r in review_freeze['sources'] if r.get('id') == photo_id), None)
            if source_hash != expected or not frozen_source_row or frozen_source_row.get('source_sha256') != source_hash:
                raise RuntimeError(f'Frozen source hash mismatch for {photo_id}')
            source, source_profile = decode_photo(path)
            if source.dtype != np.uint8 or source.ndim != 3 or source.shape[-1] != 3:
                raise RuntimeError('Production decoder did not return native uint8 RGB')

            started = time.perf_counter()
            default_result, default_pixels = process_jpeg(path, scene_aware=False, white_balance=False)
            default_seconds = time.perf_counter() - started
            if default_result.get('processing_version') != DEFAULT_VERSION:
                raise RuntimeError(f'Current-default processing version mismatch: {default_result.get("processing_version")}')
            default = default_pixels['adjusted']
            if default.shape != source.shape or default.dtype != np.uint8:
                raise RuntimeError('Current-default output changed source dimensions/type')
            default_meta = default_result

            arrays = {'original': source, 'current_default': default}
            sys.path.insert(0, str(HERE))
            from evaluate_dev import lab_metrics
            route_meta = {'current_default': {
                'version': DEFAULT_VERSION, 'metadata': default_meta,
                'compose_wall_seconds_including_worker': default_seconds,
                'source_file_sha256': source_hash,
                'source_pixels_sha256': sha_rgb(source),
                'output_pixels_sha256': sha_rgb(default),
                'descriptive_lab_changes': lab_metrics(source, default),
            }}
            plans = {}
            for preset in STYLE_PRESETS:
                t0 = time.perf_counter()
                plan = film_style.analyze_style(source, preset,
                                                technical_base=default,
                                                technical_version=DEFAULT_VERSION)
                plan_seconds = time.perf_counter() - t0
                zero_meta, zero_rgb = film_style.compose(source, plan, technical_base=default,
                                                          technical_version=DEFAULT_VERSION,
                                                          technical_strength=TECHNICAL_STRENGTH,
                                                          style_strength=0.0)
                if not np.array_equal(zero_rgb, source):
                    raise RuntimeError(f'{preset} zero-strength identity failed')
                t1 = time.perf_counter()
                style_meta, styled = film_style.compose(source, plan, technical_base=default,
                                                         technical_version=DEFAULT_VERSION,
                                                         technical_strength=TECHNICAL_STRENGTH,
                                                         style_strength=STYLE_STRENGTH)
                style_seconds = time.perf_counter() - t1
                if styled.dtype != np.uint8 or styled.shape != source.shape:
                    raise RuntimeError(f'{preset} output is not native uint8 RGB')
                arrays[preset] = styled
                plans[preset] = plan
                route_meta[preset] = {
                    'version': film_style.VERSION, 'style_strength': STYLE_STRENGTH,
                    'technical_strength': TECHNICAL_STRENGTH, 'source_based': True,
                    'zero_strength_identity_exact': True,
                    'zero_strength_metadata': jsonable(zero_meta), 'metadata': jsonable(style_meta),
                    'plan': jsonable(plan), 'plan_wall_seconds': plan_seconds,
                    'compose_wall_seconds': style_seconds,
                    'source_pixels_sha256': sha_rgb(source),
                    'output_pixels_sha256': sha_rgb(styled),
                    'descriptive_lab_changes': lab_metrics(source, styled),
                }

            outputs = {}
            for label, pixels in arrays.items():
                png_path = case_dir / f'{label}.png'
                png_started = time.perf_counter()
                png = encode_png(pixels)
                png_path.write_bytes(png)
                decoded, _ = decode_photo(png_path)
                png_wall_seconds = time.perf_counter() - png_started
                if not np.array_equal(decoded, pixels) or not has_srgb_chunk(png):
                    raise RuntimeError(f'{label} production PNG profile/decode check failed')
                outputs[label] = {'path': str(png_path.relative_to(OUT)),
                                  'png_sha256': sha_bytes(png),
                                  'decoded_rgb_sha256': sha_rgb(decoded),
                                  'png_encode_write_decode_wall_seconds': png_wall_seconds,
                                  'native_size': [int(pixels.shape[1]), int(pixels.shape[0])],
                                  'profile': 'production encode_png sRGB chunk',
                                  'source_relative_endpoints': endpoint_counts(source, pixels)}
            visuals = review_images(photo_id, arrays, row.get('category'),
                                    reviews[photo_id]['original_assessment'], mapping[photo_id])
            record = {
                'id': photo_id, 'category': row.get('category'), 'split': 'heldout',
                'source_file_sha256': source_hash,
                'source_rgb_sha256': sha_rgb(source),
                'source_profile_embedded': bool(source_profile),
                'native_size': [int(source.shape[1]), int(source.shape[0])],
                'source_review': {key: reviews[photo_id].get(key) for key in
                                  ('source_eligibility', 'subject_type', 'color_or_grayscale',
                                   'reviewer', 'confidence', 'notes')},
                'routes': route_meta, 'outputs': outputs, 'visuals': visuals,
                'memory_peak_rss_high_water_bytes_cumulative': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform != 'darwin' else 1)),
                'case_wall_seconds_including_png_and_review_artifacts': time.perf_counter() - started,
            }
            dest = case_dir / 'record.json'
            tmp_record = dest.with_suffix('.json.tmp')
            tmp_record.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
            tmp_record.replace(dest)
            case_ids.append(photo_id)
            cases[photo_id] = {k: v['png_sha256'] for k, v in outputs.items()}
            print(f'HELDOUT {photo_id} complete ({len(case_ids)}/24)', flush=True)
        except Exception as error:
            failure = {'id': photo_id, 'split': 'heldout',
                       'candidate_freeze_sha256': freeze_hash,
                       'source_manifest_sha256': sha_file(MANIFEST),
                       'error_type': type(error).__name__, 'error_message': str(error)[:1200],
                       'partial_pngs': [str(p.relative_to(OUT)) for p in sorted(case_dir.glob('*.png'))],
                       'created_unix': time.time()}
            error_path.write_text(json.dumps(failure, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            raise

    receipt = {'schema_version': 1, 'scope': 'one-time authorized held-out comparison at style 70%, technical 0%; outputs are not preference truth',
               'delivery_freeze_sha256': freeze_hash,
               'candidate_freeze_sha256': freeze_hash,
               'source_review_freeze_sha256': sha_file(REVIEW_FREEZE),
               'source_review_csv_sha256': sha_file(REVIEW_CSV),
               'manifest_sha256': sha_file(MANIFEST), 'count': len(case_ids),
               'photo_ids': case_ids, 'output_png_sha256': cases,
               'style_strength': STYLE_STRENGTH, 'technical_strength': TECHNICAL_STRENGTH,
               'comparison_columns': list(LABELS), 'review_mode': 'blind ABCDE with separate labeled engineering records',
               'created_unix': time.time()}
    (OUT / 'run_receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(f'HELDOUT evaluation complete: {len(case_ids)} cases; no repeat run permitted.', flush=True)


if __name__ == '__main__':
    main()
