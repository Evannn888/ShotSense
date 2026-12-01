"""Recover the authorized heldout run without rerendering the saved first case.

This wrapper is a separately reviewed mechanical continuation. It keeps the
frozen evaluator untouched, repairs only the source-assessment field alias at
the display/report boundary, reuses the existing private mapping, and treats
the first case's compose metadata/timings as unavailable rather than rerunning
its style candidates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
FRESH = HERE.parent
EV_PATH = HERE / 'evaluate_style_holdout_70.py'
OUT = HERE / 'heldout_run'
FREEZE = HERE / 'delivery70_freeze.json'
AUTH = HERE / 'heldout_inference_authorization.json'
RECOVERY_MANIFEST = HERE / 'recovery_manifest.json'
RECOVERY_AUTH = HERE / 'recovery_launch_authorization.json'
RECOVERY_RUN_CONTEXT = HERE / 'launch_recovery_context.json'
FIRST_CASE = 'portrait_skin-01'


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def import_evaluator():
    spec = importlib.util.spec_from_file_location('frozen_evaluate_style_holdout_70', EV_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError('Unable to import the frozen evaluator')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_frozen_gate(ev):
    """Run the frozen gate checks while allowing the existing partial OUT."""
    saved_out = ev.OUT
    sentinel = HERE / '.recovery_gate_sentinel_must_not_exist'
    if sentinel.exists():
        raise RuntimeError('Recovery gate sentinel already exists')
    ev.OUT = sentinel
    try:
        freeze_hash, review_freeze, reviews = ev.read_gates()
    finally:
        ev.OUT = saved_out
    return freeze_hash, review_freeze, reviews


def assessment_for_display(review: dict) -> str:
    """Alias the parent-reviewed source_eligibility label only at display time."""
    return str(review.get('source_eligibility') or 'uncertain')


def write_json_once(path: Path, payload: dict) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def decoded_png(ev, decode_photo, path: Path, source: np.ndarray,
                label: str) -> tuple[np.ndarray, dict]:
    raw = path.read_bytes()
    pixels, _profile = decode_photo(path)
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
        raise RuntimeError(f'{label} saved output did not decode as native uint8 RGB')
    if pixels.shape != source.shape:
        raise RuntimeError(f'{label} saved output dimensions differ from source: {pixels.shape} vs {source.shape}')
    if not ev.has_srgb_chunk(raw):
        raise RuntimeError(f'{label} saved PNG lacks the expected sRGB chunk')
    pixels_sha = ev.sha_rgb(pixels)
    return pixels, {
        'path': str(path.relative_to(OUT)),
        'png_sha256': hashlib.sha256(raw).hexdigest(),
        'decoded_rgb_sha256': pixels_sha,
        'native_size': [int(pixels.shape[1]), int(pixels.shape[0])],
        'profile': 'existing production PNG; sRGB chunk verified; production decoder roundtrip verified',
        'source_relative_endpoints': ev.endpoint_counts(source, pixels),
        'recovered_from_existing_png': True,
        'original_png_timing_persisted': False,
    }


def make_record(ev, *, row: dict, reviews: dict, mapping: dict,
                source: np.ndarray, source_hash: str, source_profile: bool,
                arrays: dict, outputs: dict, routes: dict, recovery_note: dict,
                lab_metrics) -> dict:
    photo_id = row['id']
    review = reviews[photo_id]
    assessment = assessment_for_display(review)
    visuals = ev.review_images(photo_id, arrays, row.get('category'), assessment, mapping[photo_id])
    record = {
        'id': photo_id,
        'category': row.get('category'),
        'split': 'heldout',
        'source_file_sha256': source_hash,
        'source_rgb_sha256': ev.sha_rgb(source),
        'source_profile_embedded': bool(source_profile),
        'native_size': [int(source.shape[1]), int(source.shape[0])],
        'source_review': {key: review.get(key) for key in
                          ('source_eligibility', 'subject_type', 'color_or_grayscale',
                           'reviewer', 'confidence', 'notes')},
        'routes': routes,
        'outputs': outputs,
        'visuals': visuals,
        'memory_peak_rss_high_water_bytes_cumulative': int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
            (1024 if sys.platform != 'darwin' else 1)),
        'recovery': recovery_note,
    }
    # Only new cases have a complete wall-time measurement from source decode
    # through report construction. Recovered compose timings remain unavailable.
    return record


def atomic_record(case_dir: Path, record: dict) -> None:
    target = case_dir / 'record.json'
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite an existing case record: {target}')
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(target)


def restore_first_case(ev, row: dict, reviews: dict, mapping: dict, review_freeze: dict,
                       film_style, decode_photo, default_version: str, lab_metrics) -> dict:
    """Validate saved first-case files and create reports without style compose."""
    photo_id = row['id']
    if photo_id != FIRST_CASE:
        raise RuntimeError(f'Expected the previously interrupted first case {FIRST_CASE}, got {photo_id}')
    case_dir = OUT / 'engineering' / photo_id
    expected_pngs = {'original.png', 'current_default.png',
                     'warm_film.png', 'clean_film.png', 'teal_orange.png'}
    present_pngs = {p.name for p in case_dir.glob('*.png')}
    if present_pngs != expected_pngs:
        raise RuntimeError(f'First case has an unexpected saved PNG set: {sorted(present_pngs)}')
    if (case_dir / 'record.json').exists():
        raise RuntimeError('First case already has a record; refusing to overwrite it')

    source_path = ev.source_path(row)
    source_hash = sha_file(source_path)
    expected_source_hash = row.get('sha256') or row.get('source_sha256')
    frozen_source = next((entry for entry in review_freeze.get('sources', [])
                          if entry.get('id') == photo_id), None)
    if source_hash != expected_source_hash or not frozen_source or frozen_source.get('source_sha256') != source_hash:
        raise RuntimeError('First-case source bytes do not match both frozen manifests')
    source, source_profile = decode_photo(source_path)
    if source.dtype != np.uint8 or source.ndim != 3 or source.shape[-1] != 3:
        raise RuntimeError('First-case source is not native uint8 RGB')

    arrays = {'original': source}
    outputs = {}
    for label in ev.LABELS:
        path = case_dir / f'{label}.png'
        pixels, receipt = decoded_png(ev, decode_photo, path, source, label)
        arrays[label] = pixels
        outputs[label] = receipt
    if not np.array_equal(arrays['original'], source):
        raise RuntimeError('Saved original PNG is not pixel-identical to the frozen decoded source')

    # The original route metadata and style compose plans were not persisted
    # before the failure. Do not rerun style compose; rebuild only the analysis
    # plan from source + saved default pixels and clearly mark missing timings.
    routes = {
        'current_default': {
            'version': default_version,
            'metadata_available': False,
            'metadata_recovery_note': 'Worker result metadata was not persisted before interruption; current-default PNG is preserved and verified.',
            'compose_wall_seconds_available': False,
            'source_file_sha256': source_hash,
            'source_pixels_sha256': ev.sha_rgb(source),
            'output_pixels_sha256': ev.sha_rgb(arrays['current_default']),
            'descriptive_lab_changes': lab_metrics(source, arrays['current_default']),
            'recovered_from_saved_png_without_worker_rerun': True,
        }
    }
    plans = {}
    for preset in ev.STYLE_PRESETS:
        started = time.perf_counter()
        plan = film_style.analyze_style(source, preset,
                                        technical_base=arrays['current_default'],
                                        technical_version=default_version)
        plan_seconds = time.perf_counter() - started
        plans[preset] = ev.jsonable(plan)
        routes[preset] = {
            'version': film_style.VERSION,
            'style_strength': ev.STYLE_STRENGTH,
            'technical_strength': ev.TECHNICAL_STRENGTH,
            'source_based': True,
            'plan': ev.jsonable(plan),
            'plan_reconstructed_after_interruption': True,
            'plan_reconstruction_wall_seconds': plan_seconds,
            'compose_metadata_available': False,
            'compose_wall_seconds_available': False,
            'metadata_recovery_note': 'Exact output was reused from the saved native PNG; style compose was not rerun, so compose metadata/timing were unavailable.',
            'source_pixels_sha256': ev.sha_rgb(source),
            'output_pixels_sha256': ev.sha_rgb(arrays[preset]),
            'descriptive_lab_changes': lab_metrics(source, arrays[preset]),
        }

    record = make_record(
        ev, row=row, reviews=reviews, mapping=mapping, source=source,
        source_hash=source_hash, source_profile=source_profile, arrays=arrays,
        outputs=outputs, routes=routes, lab_metrics=lab_metrics,
        recovery_note={
            'status': 'recovered_from_existing_native_outputs',
            'candidate_style_pngs_regenerated': False,
            'existing_pngs_validated_for_hash_decode_native_dimensions_and_srgb': True,
            'saved_original_exactly_matches_production_decoded_source': True,
            'saved_current_default_compared_to_worker_rerun': False,
            'style_compose_metadata_and_timings_were_not_persisted': True,
            'style_analysis_plans_reconstructed_without_style_compose': True,
            'original_failed_attempt_error_json_preserved': True,
        })
    atomic_record(case_dir, record)
    write_json_once(case_dir / 'recovery_success.json', {
        'status': 'recovered',
        'delivery_freeze_sha256': sha_file(FREEZE),
        'candidate_style_pngs_regenerated': False,
        'existing_style_png_hashes': {preset: outputs[preset]['png_sha256']
                                      for preset in ev.STYLE_PRESETS},
        'reconstructed_plan_presets': list(ev.STYLE_PRESETS),
        'created_unix': time.time(),
    })
    return {label: outputs[label]['png_sha256'] for label in ev.LABELS}


def process_new_case(ev, row: dict, reviews: dict, mapping: dict,
                     review_freeze: dict, film_style, decode_photo,
                     process_jpeg, default_version, encode_png,
                     lab_metrics) -> dict:
    photo_id = row['id']
    case_dir = OUT / 'engineering' / photo_id
    if case_dir.exists():
        raise FileExistsError(f'Refusing to rerun an existing heldout case: {photo_id}')
    case_dir.mkdir(parents=True, exist_ok=False)
    error_path = case_dir / 'error.json'
    started = time.perf_counter()
    try:
        source_path = ev.source_path(row)
        source_hash = sha_file(source_path)
        expected = row.get('sha256') or row.get('source_sha256')
        frozen_source = next((entry for entry in review_freeze.get('sources', [])
                              if entry.get('id') == photo_id), None)
        if source_hash != expected or not frozen_source or frozen_source.get('source_sha256') != source_hash:
            raise RuntimeError(f'Frozen source hash mismatch for {photo_id}')
        source, source_profile = decode_photo(source_path)
        if source.dtype != np.uint8 or source.ndim != 3 or source.shape[-1] != 3:
            raise RuntimeError('Production decoder did not return native uint8 RGB')

        t0 = time.perf_counter()
        default_result, default_pixels = process_jpeg(source_path, scene_aware=False, white_balance=False)
        default_seconds = time.perf_counter() - t0
        if default_result.get('processing_version') != default_version:
            raise RuntimeError(f'Current-default processing version mismatch for {photo_id}')
        default = default_pixels['adjusted']
        if default.shape != source.shape or default.dtype != np.uint8:
            raise RuntimeError('Current-default output changed native dimensions or type')

        arrays = {'original': source, 'current_default': default}
        routes = {'current_default': {
            'version': default_version, 'metadata': default_result,
            'compose_wall_seconds_including_worker': default_seconds,
            'source_file_sha256': source_hash,
            'source_pixels_sha256': ev.sha_rgb(source),
            'output_pixels_sha256': ev.sha_rgb(default),
            'descriptive_lab_changes': lab_metrics(source, default),
        }}
        for preset in ev.STYLE_PRESETS:
            plan_started = time.perf_counter()
            plan = film_style.analyze_style(source, preset, technical_base=default,
                                            technical_version=default_version)
            plan_seconds = time.perf_counter() - plan_started
            _, zero = film_style.compose(
                source, plan, technical_base=default, technical_version=default_version,
                technical_strength=ev.TECHNICAL_STRENGTH, style_strength=0.0)
            if not np.array_equal(zero, source):
                raise RuntimeError(f'{preset} zero-strength identity failed')
            style_started = time.perf_counter()
            style_meta, styled = film_style.compose(
                source, plan, technical_base=default, technical_version=default_version,
                technical_strength=ev.TECHNICAL_STRENGTH,
                style_strength=ev.STYLE_STRENGTH)
            style_seconds = time.perf_counter() - style_started
            if styled.dtype != np.uint8 or styled.shape != source.shape:
                raise RuntimeError(f'{preset} output is not native uint8 RGB')
            arrays[preset] = styled
            routes[preset] = {
                'version': film_style.VERSION, 'style_strength': ev.STYLE_STRENGTH,
                'technical_strength': ev.TECHNICAL_STRENGTH, 'source_based': True,
                'zero_strength_identity_exact': True,
                'zero_strength_metadata': ev.jsonable(_),
                'metadata': ev.jsonable(style_meta), 'plan': ev.jsonable(plan),
                'plan_wall_seconds': plan_seconds, 'compose_wall_seconds': style_seconds,
                'source_pixels_sha256': ev.sha_rgb(source),
                'output_pixels_sha256': ev.sha_rgb(styled),
                'descriptive_lab_changes': lab_metrics(source, styled),
            }

        outputs = {}
        for label, pixels in arrays.items():
            png_path = case_dir / f'{label}.png'
            png = encode_png(pixels)
            png_path.write_bytes(png)
            decoded, _ = decode_photo(png_path)
            if not np.array_equal(decoded, pixels) or not ev.has_srgb_chunk(png):
                raise RuntimeError(f'{label} production PNG profile/decode check failed')
            outputs[label] = {
                'path': str(png_path.relative_to(OUT)),
                'png_sha256': hashlib.sha256(png).hexdigest(),
                'decoded_rgb_sha256': ev.sha_rgb(decoded),
                'native_size': [int(pixels.shape[1]), int(pixels.shape[0])],
                'profile': 'production encode_png sRGB chunk',
                'source_relative_endpoints': ev.endpoint_counts(source, pixels),
            }
        record = make_record(
            ev, row=row, reviews=reviews, mapping=mapping, source=source,
            source_hash=source_hash, source_profile=source_profile, arrays=arrays,
            outputs=outputs, routes=routes,
            recovery_note={'status': 'fresh_case', 'candidate_style_pngs_regenerated': True},
            lab_metrics=lab_metrics)
        record['case_wall_seconds_including_png_and_review_artifacts'] = time.perf_counter() - started
        atomic_record(case_dir, record)
        return {label: outputs[label]['png_sha256'] for label in ev.LABELS}
    except Exception as error:
        failure = {
            'id': photo_id, 'split': 'heldout',
            'candidate_freeze_sha256': sha_file(FREEZE),
            'source_manifest_sha256': sha_file(ev.MANIFEST),
            'error_type': type(error).__name__, 'error_message': str(error)[:1200],
            'partial_pngs': [str(p.relative_to(OUT)) for p in sorted(case_dir.glob('*.png'))],
            'created_unix': time.time(),
        }
        write_json_once(error_path, failure)
        raise


def authorize_and_run():
    ev = import_evaluator()
    freeze_hash, review_freeze, reviews = validate_frozen_gate(ev)
    if not OUT.is_dir():
        raise RuntimeError('Existing partial heldout_run directory is required for recovery')
    if (OUT / 'run_receipt.json').exists():
        raise RuntimeError('A completed run receipt already exists; refusing another run')
    if not RECOVERY_MANIFEST.is_file() or not RECOVERY_AUTH.is_file():
        raise RuntimeError('Root-reviewed recovery manifest and launch authorization are required')
    manifest_hash = sha_file(RECOVERY_MANIFEST)
    manifest = json.loads(RECOVERY_MANIFEST.read_text(encoding='utf-8'))
    authorization = json.loads(RECOVERY_AUTH.read_text(encoding='utf-8'))
    if authorization.get('authorized_for_recovery_execution') is not True:
        raise RuntimeError('Root has not authorized this recovery execution')
    if authorization.get('recovery_manifest_sha256') != manifest_hash:
        raise RuntimeError('Recovery authorization does not bind the recovery manifest')
    if manifest.get('frozen_delivery_sha256') != freeze_hash:
        raise RuntimeError('Recovery manifest is bound to a different delivery freeze')
    if manifest.get('first_case_id') != FIRST_CASE:
        raise RuntimeError('Recovery manifest names a different interrupted first case')
    if manifest.get('original_inference_authorization_sha256') != sha_file(AUTH):
        raise RuntimeError('Original inference authorization changed after recovery review')
    if (manifest.get('source_review_freeze_sha256') != sha_file(ev.REVIEW_FREEZE)
            or manifest.get('source_review_csv_sha256') != sha_file(ev.REVIEW_CSV)):
        raise RuntimeError('Completed source review changed after recovery review')
    delivery = json.loads(FREEZE.read_text(encoding='utf-8'))
    if (delivery.get('candidate', {}).get('core_sha256') != manifest.get('core_sha256')
            or delivery.get('style_strength') != manifest.get('style_strength')
            or delivery.get('technical_strength') != manifest.get('technical_strength')):
        raise RuntimeError('Recovery manifest pixel core/dose differs from the reviewed delivery')
    for relative, expected in manifest.get('frozen_file_hashes', {}).items():
        path = ROOT / relative
        if not path.is_file() or sha_file(path) != expected:
            raise RuntimeError(f'Frozen helper changed after recovery review: {relative}')
    expected_png_names = {'original.png', 'current_default.png',
                          'warm_film.png', 'clean_film.png', 'teal_orange.png'}
    existing_png_hashes = manifest.get('existing_first_case_png_sha256')
    if not isinstance(existing_png_hashes, dict) or set(existing_png_hashes) != expected_png_names:
        raise RuntimeError('Recovery manifest must bind all five existing first-case native PNGs exactly')
    for relative, expected in existing_png_hashes.items():
        path = OUT / 'engineering' / FIRST_CASE / relative
        if not path.is_file() or sha_file(path) != expected:
            raise RuntimeError(f'Existing first-case PNG changed after recovery review: {relative}')
    historical_error = OUT / 'engineering' / FIRST_CASE / 'error.json'
    if (not historical_error.is_file()
            or sha_file(historical_error) != manifest.get('first_case_historical_error_sha256')):
        raise RuntimeError('The original first-case failure receipt changed after recovery review')
    if manifest.get('wrapper_sha256') != sha_file(Path(__file__)):
        raise RuntimeError('Recovery wrapper changed after root review')

    map_path = OUT / 'engineering' / 'private_label_map.json'
    if not map_path.is_file():
        raise RuntimeError('Existing private label map is missing; no remapping is allowed')
    # Loaded only for rendering blinded sheets; never printed, copied, or added
    # to receipts. The prior key is reused and is not regenerated.
    private_mapping = json.loads(map_path.read_text(encoding='utf-8'))['mapping_by_photo']
    rows = ev.heldout_rows()
    if len(rows) != 24 or set(private_mapping) != {row['id'] for row in rows}:
        raise RuntimeError('Existing private mapping does not match the frozen 24-row holdout set')
    for photo_id in private_mapping:
        if set(private_mapping[photo_id].keys()) != set('ABCDE') or set(private_mapping[photo_id].values()) != set(ev.LABELS):
            raise RuntimeError('Existing private mapping has an invalid per-case permutation')
    for photo_id, review in reviews.items():
        # The reviewed source_eligibility value is the assessment displayed on
        # the source context line; all other report fields remain untouched.
        review['original_assessment'] = assessment_for_display(review)

    import src.film_style as film_style
    from src.photo_input import decode_photo
    from src.lut_natural import process_jpeg, VERSION as default_version
    from src.photo_engine import encode_png
    sys.path.insert(0, str(FRESH))
    from evaluate_dev import lab_metrics
    if film_style.VERSION != 'film-style-v2' or default_version != 'natural-adaptive-lut-v2':
        raise RuntimeError('Loaded pixel routes differ from the reviewed frozen candidate')

    original_png_hashes = {
        preset: sha_file(OUT / 'engineering' / FIRST_CASE / f'{preset}.png')
        for preset in ev.STYLE_PRESETS
    }
    first_result = restore_first_case(ev, rows[0], reviews, private_mapping,
                                      review_freeze, film_style, decode_photo,
                                      default_version, lab_metrics)
    if first_result != {label: sha_file(OUT / 'engineering' / FIRST_CASE / f'{label}.png')
                        for label in ev.LABELS}:
        raise RuntimeError('Recovered first-case PNG hashes changed during record reconstruction')
    for preset, digest in original_png_hashes.items():
        if sha_file(OUT / 'engineering' / FIRST_CASE / f'{preset}.png') != digest:
            raise RuntimeError(f'Recovered first-case candidate PNG was modified: {preset}')

    cases = {FIRST_CASE: first_result}
    completed_ids = [FIRST_CASE]
    for row in rows[1:]:
        result = process_new_case(ev, row, reviews, private_mapping, review_freeze,
                                  film_style, decode_photo, process_jpeg,
                                  default_version, encode_png, lab_metrics)
        cases[row['id']] = result
        completed_ids.append(row['id'])
        print(f'HELDOUT {len(completed_ids)}/24 complete', flush=True)

    receipt = {
        'schema_version': 1,
        'scope': 'authorized heldout comparison at style 70%, technical 0%; first case recovered from already-saved native outputs after import/schema failures; no preference truth implied',
        'delivery_freeze_sha256': freeze_hash,
        'candidate_freeze_sha256': freeze_hash,
        'recovery_manifest_sha256': manifest_hash,
        'recovery_authorization_sha256': sha_file(RECOVERY_AUTH),
        'source_review_freeze_sha256': sha_file(ev.REVIEW_FREEZE),
        'source_review_csv_sha256': sha_file(ev.REVIEW_CSV),
        'manifest_sha256': sha_file(ev.MANIFEST),
        'count': len(completed_ids), 'photo_ids': completed_ids,
        'output_png_sha256': cases,
        'style_strength': ev.STYLE_STRENGTH,
        'technical_strength': ev.TECHNICAL_STRENGTH,
        'comparison_columns': list(ev.LABELS),
        'review_mode': 'blind ABCDE with separate labeled engineering records; reuse existing private map',
        'first_case_recovery': {
            'id': FIRST_CASE,
            'candidate_pngs_regenerated': False,
            'compose_metadata_and_timings_available': False,
            'plans_reconstructed_without_style_compose': True,
            'historical_error_receipt_preserved': True,
        },
        'created_unix': time.time(),
    }
    write_json_once(OUT / 'run_receipt.json', receipt)
    print('HELDOUT evaluation complete: 24 cases; recovery scope recorded.', flush=True)


def synthetic_self_test():
    """Exercise the saved-output recovery/report path with synthetic PNGs only."""
    global OUT
    ev = import_evaluator()
    from evaluate_dev import lab_metrics
    import src.film_style as film_style
    from src.photo_engine import encode_png
    from src.photo_input import decode_photo
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix='style70-recovery-selftest-') as temporary:
        temp = Path(temporary)
        saved_out = ev.OUT
        saved_wrapper_out = OUT
        saved_source_path = ev.source_path
        saved_manifest = ev.MANIFEST
        ev.OUT = temp
        OUT = temp
        try:
            height, width = 48, 64
            y, x = np.mgrid[0:height, 0:width]
            source = np.stack(((x * 3) % 256, (y * 5) % 256,
                               ((x + y) * 2) % 256), axis=-1).astype(np.uint8)
            synthetic_arrays = {'original': source}
            for idx, label in enumerate(ev.LABELS[1:], start=1):
                synthetic_arrays[label] = np.clip(source.astype(np.int16) + idx, 0, 255).astype(np.uint8)
            case_dir = temp / 'engineering' / FIRST_CASE
            case_dir.mkdir(parents=True)
            synthetic_source_path = temp / 'synthetic_source.png'
            synthetic_source_path.write_bytes(encode_png(source))
            ev.MANIFEST = temp / 'synthetic_manifest.json'
            ev.MANIFEST.write_text('{"scope":"synthetic fixture only"}\n', encoding='utf-8')
            first_png_hashes = {}
            for label, pixels in synthetic_arrays.items():
                path = case_dir / f'{label}.png'
                path.write_bytes(encode_png(pixels))
                first_png_hashes[label] = sha_file(path)
            # Supply a harmless historical error marker to prove recovery does
            # not overwrite the prior failure artifact.
            historical_error = case_dir / 'error.json'
            historical_error.write_text('{"status":"synthetic historical failure"}\n', encoding='utf-8')
            historical_error_sha = sha_file(historical_error)
            mapping = {'A': ev.LABELS[2], 'B': ev.LABELS[0], 'C': ev.LABELS[4],
                       'D': ev.LABELS[1], 'E': ev.LABELS[3]}
            review = {'photo_id': FIRST_CASE, 'source_eligibility': 'already good',
                      'subject_type': 'synthetic', 'color_or_grayscale': 'color',
                      'reviewer': 'synthetic-fixture', 'confidence': 'high', 'notes': ''}
            reviews = {FIRST_CASE: review}
            source_hash = sha_file(synthetic_source_path)
            ev.source_path = lambda _row: synthetic_source_path
            recovered_hashes = restore_first_case(
                ev,
                {'id': FIRST_CASE, 'category': 'synthetic', 'sha256': source_hash},
                reviews, {FIRST_CASE: mapping},
                {'sources': [{'id': FIRST_CASE, 'source_sha256': source_hash}]},
                film_style, decode_photo, 'natural-adaptive-lut-v2', lab_metrics)
            assert recovered_hashes == first_png_hashes
            assert sha_file(historical_error) == historical_error_sha
            loaded = json.loads((case_dir / 'record.json').read_text(encoding='utf-8'))
            visuals = loaded['visuals']
            assert (temp / visuals['blind_sheet']).is_file()
            assert (temp / visuals['labeled_overview']).is_file()
            assert (temp / visuals['native_center_crop_sheet']).is_file()
            assert loaded['source_review']['source_eligibility'] == 'already good'
            assert loaded['recovery']['candidate_style_pngs_regenerated'] is False
            assert all(loaded['routes'][preset]['compose_metadata_available'] is False
                       for preset in ev.STYLE_PRESETS)

            # Exercise the remaining-case postprocessing loop with mocked
            # in-memory pixel routes, keeping all test pixels synthetic.
            class FakeFilmStyle:
                VERSION = 'film-style-v2'

                @staticmethod
                def analyze_style(_source, preset, **_kwargs):
                    return {'preset': preset, 'synthetic_plan': True}

                @staticmethod
                def compose(source_pixels, plan, *, style_strength, **_kwargs):
                    result = source_pixels.copy()
                    if style_strength:
                        index = ev.STYLE_PRESETS.index(plan['preset'])
                        result[..., index] = np.clip(
                            result[..., index].astype(np.int16) + index + 1, 0, 255).astype(np.uint8)
                    return ({'synthetic': True, 'style_strength': style_strength}, result)

            fresh_id = 'synthetic-fresh-case'
            fresh_review = dict(review, photo_id=fresh_id)
            reviews[fresh_id] = fresh_review
            fresh_map = dict(mapping)
            frozen = {'sources': [
                {'id': FIRST_CASE, 'source_sha256': source_hash},
                {'id': fresh_id, 'source_sha256': source_hash},
            ]}
            fresh_hashes = process_new_case(
                ev,
                {'id': fresh_id, 'category': 'synthetic', 'sha256': source_hash},
                reviews,
                {fresh_id: fresh_map}, frozen,
                FakeFilmStyle, decode_photo,
                lambda _path, **_kwargs: (
                    {'processing_version': 'natural-adaptive-lut-v2'},
                    {'adjusted': source.copy()}),
                'natural-adaptive-lut-v2', encode_png,
                lambda _a, _b: {'synthetic_fixture': True})
            fresh_record = json.loads(
                (temp / 'engineering' / fresh_id / 'record.json').read_text(encoding='utf-8'))
            assert set(fresh_hashes) == set(ev.LABELS)
            assert len(fresh_record['outputs']) == len(ev.LABELS)
            assert (temp / fresh_record['visuals']['blind_sheet']).is_file()
            assert fresh_record['recovery']['status'] == 'fresh_case'
        finally:
            ev.OUT = saved_out
            OUT = saved_wrapper_out
            ev.source_path = saved_source_path
            ev.MANIFEST = saved_manifest
    return {'status': 'passed', 'scope': 'synthetic-only; no heldout photo/map access',
            'saved-first-case recovery/report/QA/sheet builder': 'passed',
            'fresh-case mocked-route/report/QA/sheet builder': 'passed',
            'existing synthetic PNG hashes unchanged': True,
            'historical error marker preserved': True,
            'review_field_alias': 'source_eligibility used at display boundary',
            'synthetic_outputs': ['blind_ABCDE.jpg', 'labeled_overview.jpg', 'center_crops100.png']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true',
                        help='Run only the synthetic report/build test; no heldout access')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(synthetic_self_test(), indent=2))
        return 0
    authorize_and_run()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
