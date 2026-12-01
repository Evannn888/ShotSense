"""Independent integrity audit for the frozen 24-photo v4 dev outputs.

Reads development originals only. Held-out manifest rows are counted as
metadata, but their paths are never resolved, stat'ed, or opened. The private
blind label map is not used.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
MANIFEST = HERE / 'acquisition' / 'frozen_manifest.json'
EXPECTED_MANIFEST_SHA256 = '55e1f952b7dec54928e8132f494ea33ce70b8066ae875d09fa4555c72c5b5272'
EXPECTED_ROUTES = {
    'current_default': 'natural-adaptive-lut-v2',
    'automatic_color_v2_1': 'automatic-color-v2.1',
    'color_lighting_v1': 'color-lighting-candidate-v1',
}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sha_rgb(pixels: np.ndarray) -> str:
    return sha_bytes(np.ascontiguousarray(pixels).tobytes())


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


def main() -> None:
    manifest_hash = sha_file(MANIFEST)
    if manifest_hash != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(f'Frozen acquisition manifest changed: {manifest_hash}')
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    entries = manifest.get('photos', manifest.get('images', manifest.get('entries')))
    if not isinstance(entries, list):
        raise RuntimeError('Frozen manifest has no photo list')
    dev = [row for row in entries if str(row.get('split', '')).lower() in ('dev', 'development', 'train-dev')]
    heldout_metadata = [row for row in entries if str(row.get('split', '')).lower() in ('holdout', 'heldout', 'held-out', 'test', 'acceptance')]
    if len(dev) != 24 or len(heldout_metadata) != 24 or len(entries) != 48:
        raise RuntimeError('Expected 24 dev and 24 held-out rows in frozen manifest')
    if len({r.get('id') or r.get('photo_id') for r in dev}) != 24:
        raise RuntimeError('Development ids are not unique')

    records_path = HERE / 'engineering' / 'records.jsonl'
    records = [json.loads(line) for line in records_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(records) != 24 or {r['id'] for r in records} != {r.get('id') or r.get('photo_id') for r in dev}:
        raise RuntimeError('Expected exactly one successful output record per development source')

    # Import the same production decoder, zero-strength blend and PNG encoder used by the app.
    from src.photo_input import decode_photo
    from src.photo_engine import blend_photo, encode_png

    checked = []
    for row in dev:
        photo_id = row.get('id') or row.get('photo_id')
        path_value = row.get('path') or row.get('local_path')
        path = Path(path_value)
        source_path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
        allowed = ((ROOT / 'data/color_lighting_fresh_v4/originals').resolve(),
                   (ROOT / 'data/color_lighting_fresh_v4/alternate_indoor_backlight').resolve())
        if not any(source_path.is_relative_to(base) for base in allowed):
            raise RuntimeError(f'Dev source escaped designated data roots: {photo_id}')
        source_file_hash = sha_file(source_path)
        expected_file_hash = row.get('sha256') or row.get('source_sha256')
        if source_file_hash != expected_file_hash:
            raise RuntimeError(f'Development source file hash mismatch: {photo_id}')
        source, source_icc_present = decode_photo(source_path)
        if source.dtype != np.uint8 or source.ndim != 3 or source.shape[-1] != 3:
            raise RuntimeError(f'Production decoder contract mismatch: {photo_id}')
        source_rgb_hash = sha_rgb(source)
        size = [int(source.shape[1]), int(source.shape[0])]
        record = next(r for r in records if r['id'] == photo_id)
        if record.get('source_sha256') != source_file_hash or record.get('native_size') != size:
            raise RuntimeError(f'Baseline source hash or native size mismatch: {photo_id}')

        source_png_path = HERE / 'engineering' / photo_id / 'original.png'
        source_png_bytes = source_png_path.read_bytes()
        source_png, source_png_icc = decode_photo(source_png_path)
        if not np.array_equal(source_png, source) or not has_srgb_chunk(source_png_bytes):
            raise RuntimeError(f'Native source PNG decode/sRGB contract mismatch: {photo_id}')

        # Exercise the app's source-preserving zero-strength output path on every dev source.
        zero_pixels = blend_photo({'original': source, 'adjusted': source}, 0.0)
        zero_png = encode_png(zero_pixels)
        with Image.open(io.BytesIO(zero_png)) as im:
            zero_decoded = np.asarray(im.convert('RGB')).copy()
        if (not np.array_equal(zero_pixels, source) or not np.array_equal(zero_decoded, source)
                or not has_srgb_chunk(zero_png)):
            raise RuntimeError(f'Zero-strength native identity contract mismatch: {photo_id}')

        route_receipts = {}
        for route, version in EXPECTED_ROUTES.items():
            info = record.get('source_metrics_and_outputs', {}).get(route)
            if not info or info.get('processing_version') != version:
                raise RuntimeError(f'Missing or unexpected worker route version: {photo_id}/{route}')
            png_path = HERE / 'engineering' / photo_id / f'{route}.png'
            png_bytes = png_path.read_bytes()
            actual_png_hash = sha_bytes(png_bytes)
            if actual_png_hash != info.get('png_sha256'):
                raise RuntimeError(f'PNG output file hash mismatch: {photo_id}/{route}')
            if not has_srgb_chunk(png_bytes):
                raise RuntimeError(f'PNG lacks production sRGB chunk: {photo_id}/{route}')
            output, output_icc_present = decode_photo(png_path)
            if output.shape != source.shape or output.dtype != np.uint8:
                raise RuntimeError(f'Native output size/dtype mismatch: {photo_id}/{route}')
            output_hash = sha_rgb(output)
            if output_hash != info.get('output_rgb_sha256') or not info.get('png_decode_exact'):
                raise RuntimeError(f'PNG decoded RGB hash mismatch: {photo_id}/{route}')
            endpoints = endpoint_counts(source, output)
            if any(endpoints[k] != info.get(k) for k in endpoints):
                raise RuntimeError(f'Endpoint-pixel receipt mismatch: {photo_id}/{route}')
            route_receipts[route] = {
                'processing_version': version,
                'native_size': size,
                'input_file_sha256': source_file_hash,
                'decoded_source_rgb_sha256': source_rgb_hash,
                'output_png_sha256': actual_png_hash,
                'decoded_output_rgb_sha256': output_hash,
                'png_decode_exact': True,
                'production_srgb_chunk': True,
                'endpoint_pixels': endpoints,
            }
            del output

        checked.append({
            'id': photo_id,
            'category': row.get('category'),
            'source_file_sha256': source_file_hash,
            'source_rgb_sha256': source_rgb_hash,
            'native_size': size,
            'source_icc_profile_present': bool(source_icc_present),
            'native_source_png_decode_exact': True,
            'zero_strength_identity_exact': True,
            'zero_strength_png_srgb_chunk': True,
            'routes': route_receipts,
        })
        del source, source_png, zero_pixels, zero_decoded

    receipt = {
        'schema_version': 1,
        'audit': 'independent frozen v4 development artifact integrity check',
        'created_unix': time.time(),
        'manifest_sha256': manifest_hash,
        'manifest_unchanged': True,
        'development_sources_checked': len(checked),
        'heldout_metadata_rows_counted': len(heldout_metadata),
        'heldout_source_paths_resolved_or_opened': 0,
        'private_blind_label_map_opened': False,
        'native_route_png_outputs_checked': sum(len(r['routes']) for r in checked),
        'production_decoder_used_for_sources_and_route_pngs': 'src.photo_input.decode_photo',
        'production_encoder_used_for_zero_strength_contract': 'src.photo_engine.encode_png',
        'zero_strength_blend_used': 'src.photo_engine.blend_photo(strength=0.0)',
        'checks': {
            'development_source_exact_hashes': True,
            'production_decode_native_rgb': True,
            'route_versions_match_frozen_baseline': True,
            'native_dimensions_match': True,
            'output_png_sha256_matches_baseline_receipt': True,
            'decoded_output_rgb_hash_matches_baseline_receipt': True,
            'production_png_srgb_chunk': True,
            'zero_strength_native_identity': True,
            'source_relative_black_full_endpoint_counts': True,
        },
        'photos': checked,
    }
    out = HERE / 'qa_receipt.json'
    temp = out.with_suffix('.json.tmp')
    temp.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(out)
    print(f'QA PASS: {len(checked)} development photos, {receipt["native_route_png_outputs_checked"]} route PNGs; held-out sources unopened; private map unopened.')


if __name__ == '__main__':
    main()
