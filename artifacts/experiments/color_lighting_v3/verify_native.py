"""Serial native-resolution acceptance receipt for the frozen color candidates.

Uses only the two existing local JPEG sources selected from quality_stage_v2's
native verification scripts. It never edits those sources or their older receipts.
"""
from __future__ import annotations

import gc
import hashlib
import io
import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from src.automatic_color import VERSION as AUTO_VERSION, process_photo as process_auto
from src.color_lighting_candidate import VERSION as CANDIDATE_VERSION, process_photo as process_candidate, recompose
from src.photo_delivery import PhotoDelivery
from src.photo_input import decode_photo

EXP = ROOT / 'artifacts/experiments/color_lighting_v3'
OUT = EXP / 'native'
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / 'native_run.log'
RECEIPT = OUT / 'native_verification.json'
FROZEN = json.loads((EXP / 'frozen_candidate.json').read_text())['files']
FROZEN_CORE = (
    'src/automatic_color.py', 'src/global_tone.py', 'src/color_lighting_candidate.py',
    'src/white_balance.py', 'src/scene_policy.py', 'src/lut_natural.py',
    'src/photo_input.py', 'src/photo_delivery.py',
)
SOURCES = [
    ('people-1-25mp', ROOT / 'data/user_photo_diagnostics/practical-stage-v1/people-1.jpg'),
    ('ahmet-50mp', ROOT / 'data/user_photo_diagnostics/handoff-sources/ahmet-yuksek-7lK0bpUj8AA-unsplash.jpg'),
]


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_array(array):
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(contiguous).cast('B')).hexdigest()


def file_state(path):
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return {'sha256': digest.hexdigest(), 'size_bytes': stat.st_size,
            'mtime_ns': stat.st_mtime_ns}


def frozen_state():
    actual = {}
    for name in FROZEN_CORE:
        path = ROOT / name
        actual[name] = {'sha256': sha_bytes(path.read_bytes()),
                        'matches_frozen': sha_bytes(path.read_bytes()) == FROZEN[name]}
    return actual


def rss_peak():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes. Record the platform/unit explicitly.
    if sys.platform == 'darwin':
        return {'value': int(value), 'unit': 'bytes'}
    return {'value': int(value), 'unit': 'KiB'}


def png_check(payload, expected, expected_sha, label):
    with Image.open(io.BytesIO(payload)) as image:
        image.load()
        info = dict(image.info)
        assert image.format == 'PNG', f'{label}: export is not PNG'
        assert image.mode == 'RGB', f'{label}: export mode is {image.mode}'
        assert list(image.size) == [expected.shape[1], expected.shape[0]], f'{label}: dimensions changed'
        assert 'srgb' in info or 'icc_profile' in info, f'{label}: PNG lacks sRGB color metadata'
        decoded = np.asarray(image)
        assert decoded.dtype == np.uint8 and decoded.shape == expected.shape, f'{label}: decoded shape changed'
        assert np.array_equal(decoded, expected), f'{label}: decoded pixels differ'
        pixel_sha = sha_array(decoded)
        assert pixel_sha == expected_sha, f'{label}: decoded pixel hash differs from JSON'
        return {'format': image.format, 'mode': image.mode, 'size': list(image.size),
                'srgb_metadata': 'srgb' in info, 'icc_metadata': 'icc_profile' in info,
                'decoded_pixel_sha256': pixel_sha, 'png_sha256': sha_bytes(payload),
                'png_bytes': len(payload)}


def delivery_pair(label, pixels, expected_original_sha, expected_adjusted_sha, output_png):
    original = pixels['original']
    adjusted = pixels['adjusted']
    assert sha_array(original) == expected_original_sha, f'{label}: source array hash disagrees with JSON'
    assert sha_array(adjusted) == expected_adjusted_sha, f'{label}: adjusted array hash disagrees with JSON'
    size = [original.shape[1], original.shape[0]]
    start = time.perf_counter()
    full = PhotoDelivery(pixels, 1.)
    full_png = full.png()
    full_encode_seconds = time.perf_counter() - start
    full_json = full.export_metadata()
    assert full_json['output_png_sha256'] == sha_bytes(full_png), f'{label}: full PNG JSON hash mismatch'
    full_decoded = png_check(full_png, adjusted, expected_adjusted_sha, label + ' full')
    output_png.write_bytes(full_png)

    start = time.perf_counter()
    zero = PhotoDelivery(pixels, 0.)
    zero_png = zero.png()
    zero_encode_seconds = time.perf_counter() - start
    zero_json = zero.export_metadata()
    assert zero_json['output_png_sha256'] == sha_bytes(zero_png), f'{label}: zero PNG JSON hash mismatch'
    zero_decoded = png_check(zero_png, original, expected_original_sha, label + ' zero')
    assert zero_json['size'] == full_json['size'] == size
    result = {
        'size': size,
        'full': {'export_json': full_json, 'png_check': full_decoded,
                 'encode_seconds': full_encode_seconds, 'saved_to': str(output_png.relative_to(ROOT))},
        'zero': {'export_json': zero_json, 'png_check': zero_decoded,
                 'encode_seconds': zero_encode_seconds},
    }
    del full, zero, full_png, zero_png, full_json, zero_json, full_decoded, zero_decoded
    gc.collect()
    return result


def check_candidate_wrong_source(plan, original_shape):
    # Tiny same-size working arrays let us prove hash rejection without another
    # native-sized allocation. Preserve the real plan hash; forge only its size
    # field so the assertion reaches the source-hash check.
    import copy
    plan_copy = copy.deepcopy(plan)
    tiny = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    plan_copy['source']['size'] = [5, 4]
    try:
        recompose(tiny, tiny.copy(), plan_copy, 0., 1.)
    except ValueError as error:
        if 'hash' not in str(error).lower() and 'source' not in str(error).lower():
            raise
        return {'rejected': True, 'reason': str(error), 'test_size': [5, 4],
                'plan_source_size': [5, 4], 'native_source_size': list(original_shape[1::-1])}
    raise AssertionError('Candidate accepted a different source with a foreign plan')


def main():
    if not all(path.is_file() for _, path in SOURCES):
        missing = [str(path) for _, path in SOURCES if not path.is_file()]
        raise FileNotFoundError('Required existing local source photo(s) missing: ' + ', '.join(missing))
    frozen_before = frozen_state()
    mismatches = [name for name, entry in frozen_before.items() if not entry['matches_frozen']]
    if mismatches:
        raise RuntimeError('Frozen candidate core hash mismatch before native check: ' + ', '.join(mismatches))

    records = []
    LOG.write_text('ShotSense color_lighting_v3 native verification\n', encoding='utf-8')
    for photo_id, path in SOURCES:
        source_before = file_state(path)
        decoded_source, icc_converted = decode_photo(path)
        width, height = decoded_source.shape[1], decoded_source.shape[0]
        pixels_mp = width * height / 1_000_000
        record = {'id': photo_id, 'source_path': str(path.relative_to(ROOT)),
                  'source_before': source_before, 'decoded_size': [width, height],
                  'megapixels': pixels_mp, 'decoded_icc_converted_to_srgb': bool(icc_converted),
                  'process_peak_rss_start': rss_peak(), 'pipelines': {}}
        del decoded_source
        gc.collect()
        with LOG.open('a', encoding='utf-8') as log:
            log.write(f'BEGIN {photo_id} size={width}x{height} ({pixels_mp:.2f} MP)\n')
            log.flush()

        # Existing automatic-color v2.1 pipeline, processed and exported serially.
        started = time.perf_counter()
        result, pixels = process_auto(path)
        process_seconds = time.perf_counter() - started
        assert result['processing_version'] == AUTO_VERSION
        assert result['input_sha256'] == source_before['sha256']
        assert result['output_size'] == [width, height]
        auto_meta = result['automatic_color']
        assert auto_meta['final_new_black_pixel_positions'] == 0
        assert auto_meta['final_new_full_pixel_positions'] == 0
        original_sha, adjusted_sha = sha_array(pixels['original']), sha_array(pixels['adjusted'])
        delivery = delivery_pair(
            photo_id + ' automatic-color', pixels, original_sha, adjusted_sha,
            OUT / f'{photo_id}--automatic-color-v2.1--full.png')
        delivery['process_seconds'] = process_seconds
        delivery['input_sha256_json_matches_source'] = True
        delivery['wb_applied'] = bool(result['white_balance']['applied'])
        delivery['wb_status'] = auto_meta.get('wb')
        delivery['source_relative_guards'] = {
            'new_black': auto_meta['final_new_black_pixel_positions'],
            'new_full': auto_meta['final_new_full_pixel_positions'],
        }
        delivery['process_peak_rss'] = rss_peak()
        record['pipelines']['automatic_color'] = delivery
        del result, pixels, auto_meta
        gc.collect()

        # Experimental source-only candidate, then strict zero/full delivery checks.
        started = time.perf_counter()
        result, pixels = process_candidate(path)
        process_seconds = time.perf_counter() - started
        assert result['processing_version'] == CANDIDATE_VERSION
        assert result['input_sha256'] == source_before['sha256']
        assert result['output_size'] == [width, height]
        original_sha = result['original_sha256']
        adjusted_sha = result['adjusted_sha256']
        assert original_sha == sha_array(pixels['original'])
        assert adjusted_sha == sha_array(pixels['adjusted'])
        candidate_meta = result
        delivery = delivery_pair(
            photo_id + ' color-lighting-candidate', pixels, original_sha, adjusted_sha,
            OUT / f'{photo_id}--color-lighting-candidate-v1--full.png')
        delivery['process_seconds'] = process_seconds
        delivery['input_sha256_json_matches_source'] = True
        delivery['wb_applied'] = bool(candidate_meta['white_balance']['applied'])
        delivery['wb_reason'] = candidate_meta['white_balance'].get('reason')
        delivery['tone_plan_source_sha256_matches_original'] = (
            candidate_meta['tone_plan']['source']['sha256'] == original_sha)
        delivery['source_relative_guards'] = candidate_meta['source_relative_guards']

        start = time.perf_counter()
        zero_meta, zero_adjusted = recompose(
            pixels['original'], pixels['color_base'], candidate_meta['tone_plan'], 0., 0.)
        zero_recompose_seconds = time.perf_counter() - start
        assert np.array_equal(zero_adjusted, pixels['original']), 'Candidate recompose 0/0 was not exact source'
        assert zero_meta['output_sha256'] == original_sha
        assert candidate_meta['tone_plan']['source']['sha256'] == original_sha
        wrong_source = check_candidate_wrong_source(
            candidate_meta['tone_plan'], pixels['original'].shape)
        delivery['recompose_0_0_exact'] = True
        delivery['recompose_0_0_seconds'] = zero_recompose_seconds
        delivery['foreign_plan_rejected_by_source_hash'] = wrong_source
        delivery['process_peak_rss'] = rss_peak()
        record['pipelines']['color_lighting_candidate'] = delivery
        del result, pixels, candidate_meta, zero_meta, zero_adjusted
        gc.collect()

        source_after = file_state(path)
        assert source_after == source_before, f'Source file changed during processing: {photo_id}'
        record['source_after'] = source_after
        record['source_unchanged'] = True
        record['process_peak_rss_end'] = rss_peak()
        records.append(record)
        with LOG.open('a', encoding='utf-8') as log:
            log.write(f'PASS {photo_id} unchanged_source=true peak_rss={record["process_peak_rss_end"]}\n')
            log.flush()
        print(f'PASS {photo_id}: {width}x{height}, {pixels_mp:.2f} MP; '
              f'process peak RSS {record["process_peak_rss_end"]}', flush=True)

    frozen_after = frozen_state()
    if frozen_after != frozen_before:
        raise RuntimeError('Frozen candidate core hashes changed during native check')
    wb_25mp = records[0]['pipelines']['automatic_color']['wb_applied']
    if not wb_25mp:
        raise AssertionError('Selected ~25MP control did not exercise a WB correction')
    receipt = {
        'schema_version': 1,
        'scope': 'two existing local rendered JPEGs; native pixel/export integrity only',
        'versions': {'automatic_color': AUTO_VERSION, 'candidate': CANDIDATE_VERSION},
        'process_peak_rss_platform': sys.platform,
        'resource_ru_maxrss_note': ('Linux ru_maxrss is KiB; value is process peak high-water mark, '
                                    'cumulative across this serial run, not per-photo allocation.'),
        'frozen_candidate_core_hashes_before': frozen_before,
        'frozen_candidate_core_hashes_after': frozen_after,
        'frozen_candidate_core_unchanged': frozen_before == frozen_after,
        'records': records,
        'aesthetic_acceptance': 'not assessed by this integrity run',
        'gpu_speed_claim': 'none; processing timings are CPU/model environment wall time',
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    with LOG.open('a', encoding='utf-8') as log:
        log.write(f'COMPLETE frozen_core_unchanged=true photos={len(records)}\n')
    print(f'Wrote {RECEIPT.relative_to(ROOT)}', flush=True)


if __name__ == '__main__':
    main()
