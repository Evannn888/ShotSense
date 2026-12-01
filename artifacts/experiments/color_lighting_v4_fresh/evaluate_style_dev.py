"""Serial, development-only evaluator for the audited film-style API.

This harness never resolves or opens a held-out source. It compares the source,
the already-frozen v4 current default, and three source-based style presets.
It is intentionally not a held-out evaluator.
"""
from __future__ import annotations

import argparse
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
OUT = HERE / 'film_style_v1'
SELECTION_SOURCE = HERE / 'film_style_v1' / 'initial_six_selection.json'
sys.path.insert(0, str(ROOT))
MANIFEST = HERE / 'acquisition' / 'frozen_manifest.json'
BASELINE = HERE / 'baseline_source_freeze.json'
BASELINE_ENGINEERING = HERE / 'engineering'
EXPECTED_MANIFEST_SHA256 = '55e1f952b7dec54928e8132f494ea33ce70b8066ae875d09fa4555c72c5b5272'
STYLE_PRESETS = ('warm_film', 'clean_film', 'teal_orange')
CATEGORY_ORDER = ('portrait_skin', 'indoor_mixedlight', 'backlight_highcontrast',
                  'landscape_flatlight', 'sunset_warmintent', 'night_dimintent')
COMPARISON_COLUMNS = ('original', 'current_default') + STYLE_PRESETS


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
    return {
        'new_black_pixel_positions': int(new_black.sum()),
        'new_full_pixel_positions': int(new_full.sum()),
        'new_full_channel_values': int(new_full_channels.sum()),
        'source_black_pixel_positions': int(np.all(source == 0, axis=-1).sum()),
        'result_black_pixel_positions': int(np.all(output == 0, axis=-1).sum()),
        'source_full_pixel_positions': int(np.any(source == 255, axis=-1).sum()),
        'result_full_pixel_positions': int(np.any(output == 255, axis=-1).sum()),
    }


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


def manifest_rows():
    if sha_file(MANIFEST) != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError('Frozen acquisition manifest changed')
    payload = json.loads(MANIFEST.read_text(encoding='utf-8'))
    rows = payload.get('photos', payload.get('images', payload.get('entries')))
    if not isinstance(rows, list):
        raise ValueError('Frozen manifest has no photo rows')
    selected = []
    seen = set()
    for row in rows:
        split = str(row.get('split', row.get('partition', ''))).lower()
        if split in ('holdout', 'heldout', 'held-out', 'test', 'acceptance'):
            continue  # Do not resolve, stat, hash, or open held-out source paths.
        if split not in ('dev', 'development', 'train-dev'):
            raise ValueError('Unrecognized non-held-out manifest split')
        photo_id = row.get('id') or row.get('photo_id')
        if not isinstance(photo_id, str) or not photo_id or photo_id in seen:
            raise ValueError('Development ids must be unique and nonempty')
        seen.add(photo_id)
        selected.append(dict(row, id=photo_id))
    if len(selected) != 24:
        raise RuntimeError(f'Expected 24 development rows, found {len(selected)}')
    return selected


def resolve_dev_path(row) -> Path:
    value = row.get('path') or row.get('local_path') or row.get('source')
    if not isinstance(value, str):
        raise ValueError('Development source lacks a path')
    path = Path(value)
    path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    allowed = ((ROOT / 'data/color_lighting_fresh_v4/originals').resolve(),
               (ROOT / 'data/color_lighting_fresh_v4/alternate_indoor_backlight').resolve())
    if not any(os.path.commonpath((str(parent), str(path))) == str(parent) for parent in allowed):
        raise ValueError('Development source is outside the designated frozen data roots')
    return path


def candidate_identity(expected_version):
    import src.film_style as film_style
    import PIL
    import torch
    core_path = ROOT / 'src' / 'film_style.py'
    if not core_path.is_file():
        raise FileNotFoundError('Audited candidate core src/film_style.py is unavailable')
    required = ('VERSION', 'PRESETS', 'analyze_style', 'compose')
    if any(not hasattr(film_style, key) for key in required):
        raise RuntimeError('Film-style API differs from the reviewed evaluator interface')
    if tuple(film_style.PRESETS) != STYLE_PRESETS:
        raise RuntimeError(f'Unexpected film-style preset order: {film_style.PRESETS!r}')
    if film_style.VERSION != expected_version:
        raise RuntimeError(f'Cycle expects {expected_version!r}, core reports {film_style.VERSION!r}')
    return film_style, {
        'version': str(film_style.VERSION),
        'core_path': str(core_path.relative_to(ROOT)),
        'core_sha256': sha_file(core_path),
        'evaluator_sha256': sha_file(Path(__file__).resolve()),
        'render_decode_helper_sha256': {
            name: sha_file(ROOT / name) for name in (
                'src/film_style.py', 'src/adaptive_lut.py',
                'src/photo_input.py', 'src/photo_engine.py', 'src/lut_natural.py',
            )
        },
        'focused_contract_test_sha256': sha_file(ROOT / 'tests/test_film_style.py'),
        'focused_contract_test_receipt_sha256': sha_file(OUT / 'test_receipt.xml') if (OUT / 'test_receipt.xml').is_file() else None,
        'gamut_ramp_audit_receipt_sha256': sha_file(OUT / 'color_patch_hue_check.json') if (OUT / 'color_patch_hue_check.json').is_file() else None,
        'pillow_version': PIL.__version__,
        'torch_version': torch.__version__,
        'preset_order': list(film_style.PRESETS),
        'api': 'analyze_style(source_rgb, preset); compose(source_rgb, plan, technical_base=None, technical_strength=0.0, style_strength=1.0)',
    }


def freeze_candidate(entries, candidate):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'candidate_freeze.json'
    source_freeze_hash = sha_file(BASELINE)
    payload = {
        'schema_version': 1,
        'scope': 'film-style candidate code/development source freeze; no held-out access',
        'candidate': candidate,
        'manifest_sha256': sha_file(MANIFEST),
        'baseline_source_freeze_sha256': source_freeze_hash,
        'evaluation_protocol_sha256': sha_file(HERE / 'PROTOCOL.md'),
        'style_cycle_amendment_sha256': sha_file(OUT / 'ARCHITECTURE_AMENDMENT.md'),
        'style_brief_sha256': sha_file(HERE / 'STYLE_BRIEF.zh-CN.md'),
        'fixed_first_six_selection_sha256': sha_file(SELECTION_SOURCE),
        'current_default_equivalence_dev_sha256': sha_file(OUT / 'current_default_equivalence_dev.json') if (OUT / 'current_default_equivalence_dev.json').is_file() else None,
        'frozen_evaluation_files': {
            rel: sha_file(ROOT / rel) for rel in (
                'artifacts/experiments/color_lighting_v4_fresh/evaluate_style_dev.py',
                'artifacts/experiments/color_lighting_v4_fresh/evaluate_dev.py',
                'artifacts/experiments/color_lighting_v4_fresh/evaluate_style_holdout.py',
                'artifacts/experiments/color_lighting_v4_fresh/film_style_v2/prepare_holdout_sources.py',
            ) if (ROOT / rel).is_file()
        },
        'development_source_hashes': {row['id']: row.get('sha256') or row.get('source_sha256') for row in entries},
        'execution': {'python': sys.version, 'numpy': np.__version__, 'platform': sys.platform},
        'created_unix': time.time(),
    }
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        for key in ('candidate', 'manifest_sha256', 'baseline_source_freeze_sha256',
                    'evaluation_protocol_sha256', 'current_default_equivalence_dev_sha256',
                    'style_cycle_amendment_sha256', 'style_brief_sha256',
                    'fixed_first_six_selection_sha256', 'frozen_evaluation_files',
                    'development_source_hashes'):
            if old.get(key) != payload.get(key):
                raise RuntimeError(f'Film-style candidate freeze mismatch at {key}; preserve prior evidence')
        return old, sha_file(path)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)
    return payload, sha_file(path)


def selected_first_per_category(entries):
    by_category = {}
    for row in entries:  # preserves the immutable manifest order
        by_category.setdefault(row.get('category'), row)
    if set(by_category) != set(CATEGORY_ORDER):
        raise RuntimeError(f'Unexpected development categories: {sorted(by_category)}')
    return [by_category[category] for category in CATEGORY_ORDER]


def choose_batch(entries, first_six, limit):
    if not SELECTION_SOURCE.is_file():
        raise FileNotFoundError('Root-approved fixed first-six selection is missing')
    selected = json.loads(SELECTION_SOURCE.read_text(encoding='utf-8'))
    expected = [row['id'] for row in selected_first_per_category(entries)]
    if selected.get('photo_ids') != expected or selected.get('manifest_sha256') != sha_file(MANIFEST):
        raise RuntimeError('Frozen first-six source selection differs from the protocol rule')
    selection_path = OUT / 'initial_six_selection.json'
    OUT.mkdir(parents=True, exist_ok=True)
    if selection_path.exists() and selection_path.read_bytes() != SELECTION_SOURCE.read_bytes():
        raise RuntimeError('Cycle-specific source selection differs; preserve prior evidence')
    if not selection_path.exists():
        selection_path.write_bytes(SELECTION_SOURCE.read_bytes())
    selected_ids = set(selected['photo_ids'])
    batch = [r for r in entries if r['id'] in selected_ids] if first_six else entries
    if limit is not None:
        batch = batch[:limit]
    return batch


def write_png(path: Path, pixels: np.ndarray):
    from src.photo_engine import encode_png
    data = encode_png(pixels)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    from src.photo_input import decode_photo
    decoded, _ = decode_photo(path)
    return {
        'png_sha256': sha_bytes(data),
        'decoded_rgb_sha256': sha_rgb(decoded),
        'png_decode_exact': bool(np.array_equal(decoded, pixels)),
        'production_srgb_chunk': has_srgb_chunk(data),
    }


def make_review_sheets(photo_id, source, default, looks, category, outdir, mapping, review_mode):
    engineering = outdir / 'engineering' / photo_id
    engineering.mkdir(parents=True, exist_ok=True)
    columns = [('original', source), ('current_default', default)] + [(preset, looks[preset]) for preset in STYLE_PRESETS]
    max_edge = 520
    def thumb(pixels):
        image = Image.fromarray(pixels, 'RGB')
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        return image
    cell_w = max(240, max(thumb(p).width for _, p in columns))
    cell_h = max(210, max(thumb(p).height for _, p in columns))
    overview = Image.new('RGB', (cell_w * len(columns), cell_h + 30), 'white')
    draw = ImageDraw.Draw(overview)
    for index, (name, pixels) in enumerate(columns):
        draw.text((index * cell_w + 6, 6), name, fill='black')
        im = thumb(pixels)
        overview.paste(im, (index * cell_w + (cell_w - im.width) // 2,
                            30 + (cell_h - im.height) // 2))
    overview_path = engineering / 'labeled_overview.jpg'
    overview.save(overview_path, quality=94, subsampling=0)

    blind_path = None
    if mapping is not None:
        blind = outdir / 'blind_review' / photo_id
        blind.mkdir(parents=True, exist_ok=True)
        key_order = [mapping[chr(ord('A') + i)] for i in range(5)]
        blind_img = Image.new('RGB', (cell_w * 5, cell_h + 30), 'white')
        blind_draw = ImageDraw.Draw(blind_img)
        source_map = dict(columns)
        for index, label in enumerate(key_order):
            blind_draw.text((index * cell_w + 6, 6), chr(ord('A') + index), fill='black')
            im = thumb(source_map[label])
            blind_img.paste(im, (index * cell_w + (cell_w - im.width) // 2,
                                 30 + (cell_h - im.height) // 2))
        blind_path = blind / 'blind_ABCDE.jpg'
        blind_img.save(blind_path, quality=94, subsampling=0)

    h, w = source.shape[:2]
    side = min(256, h, w)
    left, top = (w - side) // 2, (h - side) // 2
    crop_box = [left, top, left + side, top + side]
    crop = Image.new('RGB', (side * 5, side + 26), 'white')
    cd = ImageDraw.Draw(crop)
    for index, (name, pixels) in enumerate(columns):
        Image.fromarray(pixels[top:top + side, left:left + side], 'RGB').save(engineering / f'{name}_center100.png')
        cd.text((index * side + 3, 3), name, fill='black')
        crop.paste(Image.fromarray(pixels[top:top + side, left:left + side], 'RGB'), (index * side, 26))
    crop_path = engineering / 'center_crops100.png'
    crop.save(crop_path)
    return {
        'category': category,
        'overview': str(overview_path.relative_to(outdir)),
        'blind_sheet': str(blind_path.relative_to(outdir)) if blind_path else None,
        'native_center_crop_sheet': str(crop_path.relative_to(outdir)),
        'crop_box_xyxy': crop_box,
        'review_mode': review_mode,
    }


def run_one(row, film_style, candidate, mapping, review_mode):
    from src.photo_input import decode_photo
    from src.photo_engine import blend_photo

    photo_id = row['id']
    source_path = resolve_dev_path(row)
    source_file_hash = sha_file(source_path)
    expected_hash = row.get('sha256') or row.get('source_sha256')
    if source_file_hash != expected_hash:
        raise RuntimeError(f'Development source hash mismatch for {photo_id}')
    source, source_profile = decode_photo(source_path)
    if source.dtype != np.uint8 or source.ndim != 3 or source.shape[-1] != 3:
        raise RuntimeError(f'Production decoder contract failed for {photo_id}')
    native_shape = list(source.shape)

    baseline_row_path = BASELINE_ENGINEERING / f'{photo_id}.json'
    baseline_row = json.loads(baseline_row_path.read_text(encoding='utf-8'))
    default_info = baseline_row['source_metrics_and_outputs']['current_default']
    default_path = BASELINE_ENGINEERING / photo_id / 'current_default.png'
    if sha_file(default_path) != default_info['png_sha256']:
        raise RuntimeError(f'Frozen current-default output hash mismatch for {photo_id}')
    default, default_profile = decode_photo(default_path)
    if default.shape != source.shape or sha_rgb(default) != default_info['output_rgb_sha256']:
        raise RuntimeError(f'Frozen current-default native RGB mismatch for {photo_id}')

    # An arbitrary candidate endpoint suffices for this general production delivery identity check.
    zero = blend_photo({'original': source, 'adjusted': default}, 0.0)
    if not np.array_equal(zero, source):
        raise RuntimeError(f'Production zero-strength blend is not exact identity for {photo_id}')

    looks = {}
    plans = {}
    route_records = {}
    photo_dir = OUT / 'engineering' / photo_id
    photo_dir.mkdir(parents=True, exist_ok=True)
    for preset in STYLE_PRESETS:
        started = time.perf_counter()
        plan = film_style.analyze_style(source, preset)
        plan_seconds = time.perf_counter() - started
        # Verify the required source-based zero-strength identity for every preset plan.
        zero_meta, zero_pixels = film_style.compose(source, plan, technical_base=None,
                                                     technical_strength=0.0, style_strength=0.0)
        if not isinstance(zero_pixels, np.ndarray) or not np.array_equal(zero_pixels, source):
            raise RuntimeError(f'{preset} zero-strength exact identity failed for {photo_id}')
        compose_started = time.perf_counter()
        metadata, pixels = film_style.compose(source, plan, technical_base=None,
                                               technical_strength=0.0, style_strength=1.0)
        compose_seconds = time.perf_counter() - compose_started
        if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
                or pixels.shape != source.shape):
            raise RuntimeError(f'{preset} style output is not native uint8 RGB for {photo_id}')
        looks[preset] = pixels
        plan_payload = jsonable(plan)
        plans[preset] = plan_payload
        output_path = photo_dir / f'{preset}.png'
        png_started = time.perf_counter()
        png_info = write_png(output_path, pixels)
        png_wall_seconds = time.perf_counter() - png_started
        if not png_info['png_decode_exact'] or not png_info['production_srgb_chunk']:
            raise RuntimeError(f'{preset} PNG profile/decode contract failed for {photo_id}')
        if png_info['decoded_rgb_sha256'] != sha_rgb(pixels):
            raise RuntimeError(f'{preset} PNG decoded output hash mismatch for {photo_id}')
        route_records[preset] = {
            'version': candidate['version'],
            'native_size': [int(source.shape[1]), int(source.shape[0])],
            'style_strength': 1.0,
            'technical_strength': 0.0,
            'source_based': True,
            'zero_strength_identity_exact': True,
            'zero_strength_metadata': jsonable(zero_meta),
            'metadata': jsonable(metadata),
            'plan': plan_payload,
            'plan_wall_seconds': plan_seconds,
            'compose_wall_seconds': compose_seconds,
            'png_encode_write_decode_wall_seconds': png_wall_seconds,
            'output_rgb_sha256': sha_rgb(pixels),
            'output_png': png_info,
            'source_relative_endpoints': endpoint_counts(source, pixels),
            'descriptive_lab_changes': __import__('evaluate_dev').lab_metrics(source, pixels),
            'memory_peak_rss_high_water_bytes_cumulative': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform != 'darwin' else 1)),
        }
        del zero_pixels

    viz = make_review_sheets(photo_id, source, default, looks, row.get('category'), OUT, mapping, review_mode)
    record = {
        'id': photo_id,
        'category': row.get('category'),
        'split': 'development',
        'source_path': str(source_path.relative_to(ROOT)),
        'source_file_sha256': source_file_hash,
        'source_rgb_sha256': sha_rgb(source),
        'source_profile_embedded': bool(source_profile),
        'native_size': [int(source.shape[1]), int(source.shape[0])],
        'current_default': {
            'version': default_info['processing_version'],
            'baseline_png_sha256': default_info['png_sha256'],
            'decoded_rgb_sha256': sha_rgb(default),
            'profile_embedded': bool(default_profile),
            'source_baseline_receipt': str(baseline_row_path.relative_to(ROOT)),
            'descriptive_lab_changes': __import__('evaluate_dev').lab_metrics(source, default),
        },
        'review_disclosure': {
            'originals_previously_reviewed_source_only': True,
            'portrait_skin_02_baseline_smoke_behavior_partially_disclosed': photo_id == 'portrait_skin-02',
            'new_style_candidate_mapping_opened': False,
            'review_mode': review_mode,
            'reviewer_evidence': 'root visual review is assistant feedback, not independent human preference acceptance',
        },
        'style_candidate': route_records,
        'visuals': viz,
    }
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cycle', choices=('v1', 'v2'), default='v1', help='Writes to an immutable cycle-specific directory')
    batch_group = parser.add_mutually_exclusive_group()
    batch_group.add_argument('--first-six', action='store_true', help='Run the fixed first development photo in each category')
    batch_group.add_argument('--remaining-dev', action='store_true', help='Run the other development rows only after a root receipt approves this exact six-image run and candidate freeze')
    parser.add_argument('--limit', type=int, default=None, help='Additional development-only cap; never selects held-out rows')
    args = parser.parse_args()
    global OUT
    OUT = HERE / f'film_style_{args.cycle}'
    if args.cycle == 'v2' and not (args.first_six or args.remaining_dev):
        raise RuntimeError('V2 requires either --first-six or a separately gated --remaining-dev run')
    if args.cycle == 'v1' and args.remaining_dev:
        raise RuntimeError('--remaining-dev is only available for the v2 candidate cycle')
    if args.limit is not None and args.limit <= 0:
        raise ValueError('--limit must be positive')
    if args.cycle == 'v2' and args.limit is not None:
        raise RuntimeError('The v2 candidate only runs the exact six-source or exact eighteen-source authorized batches')
    entries = manifest_rows()
    expected_version = f'film-style-{args.cycle}'
    film_style, candidate = candidate_identity(expected_version)
    if args.cycle == 'v2' and not (OUT / 'current_default_equivalence_dev.json').is_file():
        raise RuntimeError('V2 freeze requires the documented development-only current-default exact-pixel equivalence check')
    if args.cycle == 'v2' and not (OUT / 'test_receipt.xml').is_file():
        raise RuntimeError('V2 freeze requires the completed focused contract test receipt')
    if args.cycle == 'v2' and not (OUT / 'color_patch_hue_check.json').is_file():
        raise RuntimeError('V2 freeze requires the all-six-color ramp continuity audit receipt')
    candidate_freeze, candidate_freeze_hash = freeze_candidate(entries, candidate)
    batch = choose_batch(entries, args.first_six, args.limit)
    first_six_receipt = OUT / 'first_six_run_receipt.json'
    if args.cycle == 'v2' and args.remaining_dev:
        approval_path = OUT / 'first_six_review_approval.json'
        if not first_six_receipt.is_file() or not approval_path.is_file():
            raise RuntimeError('Remaining development is gated on a completed six-image receipt and root approval receipt')
        receipt = json.loads(first_six_receipt.read_text(encoding='utf-8'))
        approval = json.loads(approval_path.read_text(encoding='utf-8'))
        receipt_hash = sha_file(first_six_receipt)
        if receipt.get('candidate_freeze_sha256') != candidate_freeze_hash or receipt.get('photo_ids') != [r['id'] for r in selected_first_per_category(entries)]:
            raise RuntimeError('First-six run receipt does not bind this exact candidate/source selection')
        if approval.get('approved_for_remaining_dev') is not True:
            raise RuntimeError('Root has not approved the remaining development batch')
        if approval.get('candidate_freeze_sha256') != candidate_freeze_hash or approval.get('first_six_run_receipt_sha256') != receipt_hash:
            raise RuntimeError('Root approval does not bind the exact candidate and first-six receipt')
        if args.limit is not None:
            raise RuntimeError('--limit is prohibited for the gated remainder; the batch is the exact 18 remaining rows')
        selected_ids = set(json.loads(SELECTION_SOURCE.read_text(encoding='utf-8'))['photo_ids'])
        batch = [r for r in entries if r['id'] not in selected_ids]
        if len(batch) != 18:
            raise RuntimeError(f'Expected the exact 18 remaining development rows, found {len(batch)}')
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = None
    review_mode = 'open labeled development review; not blind' if args.cycle == 'v2' else 'blind ABCDE plus separate labeled engineering review'
    if args.cycle == 'v1':
        key_path = OUT / 'engineering' / 'private_label_map.json'
        key_path.parent.mkdir(parents=True, exist_ok=True)
        if key_path.exists():
            key = json.loads(key_path.read_text(encoding='utf-8'))
            mapping = key['mapping_by_photo']
        else:
            seed = int.from_bytes(os.urandom(16), 'big')
            rng = random.Random(seed)
            mapping = {}
            for entry in entries:
                order = list(COMPARISON_COLUMNS)
                rng.shuffle(order)
                mapping[entry['id']] = {chr(ord('A') + i): label for i, label in enumerate(order)}
            key = {'notice': 'Private style comparison map. Do not inspect until all development reviews are recorded.',
                   'random_seed': seed, 'mapping_by_photo': mapping}
            temp_key = key_path.with_suffix('.json.tmp')
            temp_key.write_text(json.dumps(key, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            temp_key.replace(key_path)
            try:
                key_path.chmod(0o600)
            except OSError:
                pass
        if set(mapping) != {r['id'] for r in entries}:
            raise RuntimeError('Private style map does not match the frozen development ids')
    else:
        # V2 is an explicitly open development review because v1 was already reviewed labeled.
        # Never create or expose another A/B key for this pass.
        map_marker = OUT / 'engineering' / 'review_mode.json'
        map_marker.parent.mkdir(parents=True, exist_ok=True)
        marker = {'mode': review_mode,
                  'reason': 'Root reviewed the v1 labeled development examples and requested an open iterative v2 review.',
                  'v1_freeze_sha256': sha_file(HERE / 'film_style_v1' / 'candidate_freeze.json'),
                  'fixed_source_selection_sha256': sha_file(SELECTION_SOURCE)}
        if map_marker.exists() and json.loads(map_marker.read_text(encoding='utf-8')) != marker:
            raise RuntimeError('V2 review-mode receipt differs; preserve prior evidence')
        if not map_marker.exists():
            map_marker.write_text(json.dumps(marker, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    for row in batch:
        photo_id = row['id']
        record_path = OUT / 'engineering' / f'{photo_id}.json'
        error_path = OUT / 'engineering' / photo_id / 'error.json'
        if error_path.exists():
            raise RuntimeError(f'Existing failure receipt for {photo_id}; preserve and report before retry')
        if record_path.exists():
            saved = json.loads(record_path.read_text(encoding='utf-8'))
            if (saved.get('source_file_sha256') != (row.get('sha256') or row.get('source_sha256'))
                    or saved.get('native_size') is None):
                raise RuntimeError(f'Existing style result source mismatch for {photo_id}')
            for preset in STYLE_PRESETS:
                route = saved.get('style_candidate', {}).get(preset)
                path = OUT / 'engineering' / photo_id / f'{preset}.png'
                if not route or not path.is_file() or sha_file(path) != route['output_png']['png_sha256']:
                    raise RuntimeError(f'Existing style result receipt mismatch for {photo_id}/{preset}')
            continue
        print(f"Processing style development {photo_id}", flush=True)
        try:
            record = run_one(row, film_style, candidate,
                             mapping[photo_id] if mapping is not None else None,
                             review_mode)
        except Exception as error:
            photo_dir = OUT / 'engineering' / photo_id
            photo_dir.mkdir(parents=True, exist_ok=True)
            failure = {
                'id': photo_id,
                'split': 'development',
                'route': 'film_style_candidate_or_contract',
                'source_manifest_sha256': sha_file(MANIFEST),
                'source_file_sha256': row.get('sha256') or row.get('source_sha256'),
                'candidate_freeze_sha256': candidate_freeze_hash,
                'error_type': type(error).__name__,
                'error_message': str(error)[:1000],
                'partial_pngs': [str(p.relative_to(OUT)) for p in sorted(photo_dir.glob('*.png'))],
                'created_unix': time.time(),
            }
            temp_error = error_path.with_suffix('.json.tmp')
            temp_error.write_text(json.dumps(failure, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            temp_error.replace(error_path)
            raise
        temp_record = record_path.with_suffix('.json.tmp')
        temp_record.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
        temp_record.replace(record_path)

    if args.cycle == 'v2' and args.first_six:
        first_ids = [r['id'] for r in selected_first_per_category(entries)]
        case_hashes = {}
        for photo_id in first_ids:
            case_record = json.loads((OUT / 'engineering' / f'{photo_id}.json').read_text(encoding='utf-8'))
            case_hashes[photo_id] = {
                preset: case_record['style_candidate'][preset]['output_png']['png_sha256']
                for preset in STYLE_PRESETS
            }
        payload = {
            'schema_version': 1,
            'scope': 'v2 fixed-first-six development run receipt',
            'candidate_freeze_sha256': candidate_freeze_hash,
            'manifest_sha256': sha_file(MANIFEST),
            'photo_ids': first_ids,
            'style_output_png_sha256': case_hashes,
            'review_mode': 'open labeled development review; not blind',
            'created_unix': time.time(),
        }
        if first_six_receipt.exists():
            old = json.loads(first_six_receipt.read_text(encoding='utf-8'))
            comparable = dict(payload)
            comparable.pop('created_unix', None)
            old_comparable = dict(old)
            old_comparable.pop('created_unix', None)
            if old_comparable != comparable:
                raise RuntimeError('Existing first-six receipt differs; preserve prior evidence')
        else:
            temp = first_six_receipt.with_suffix('.json.tmp')
            temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            temp.replace(first_six_receipt)

    print(f"STYLE DEV {args.cycle.upper()} CHECKPOINT: {len(batch)} selected; candidate freeze {candidate_freeze_hash}; held-out source files unopened.", flush=True)


if __name__ == '__main__':
    main()
