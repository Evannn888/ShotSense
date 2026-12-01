"""Per-preset native-resolution PNG round-trip check for film-style-v2.

Run each preset in a fresh process so ru_maxrss is attributable to one case:
    venv/bin/python artifacts/experiments/color_lighting_v4_fresh/film_style_v1/verify_native_profile.py warm_film
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from src.film_style import PRESETS, VERSION, analyze_style, compose
from src.photo_engine import encode_png
from src.photo_input import decode_photo

SOURCE = ROOT / 'data/user_photo_diagnostics/handoff-sources/ahmet-yuksek-7lK0bpUj8AA-unsplash.jpg'
OUT = ROOT / 'artifacts/experiments/color_lighting_v4_fresh/film_style_v2/native'


def array_sha256(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast('B')).hexdigest()


def file_state(path):
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return {'sha256': digest.hexdigest(), 'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def peak_rss():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {'value': int(raw), 'unit': 'KiB' if sys.platform != 'darwin' else 'bytes'}


def verify_png(payload, expected, label):
    with Image.open(__import__('io').BytesIO(payload)) as image:
        image.load()
        info = dict(image.info)
        assert image.format == 'PNG', f'{label}: format is {image.format}'
        assert image.mode == 'RGB', f'{label}: mode is {image.mode}'
        assert list(image.size) == [expected.shape[1], expected.shape[0]], f'{label}: size mismatch'
        assert 'srgb' in info or 'icc_profile' in info, f'{label}: no sRGB metadata'
        decoded = np.asarray(image)
        assert decoded.dtype == np.uint8 and decoded.shape == expected.shape
        assert np.array_equal(decoded, expected), f'{label}: decoded pixels mismatch'
        return {
            'format': image.format, 'mode': image.mode,
            'size': [int(image.width), int(image.height)],
            'srgb_metadata': 'srgb' in info, 'icc_metadata': 'icc_profile' in info,
            'decoded_pixel_sha256': array_sha256(decoded),
            'png_sha256': hashlib.sha256(payload).hexdigest(), 'png_bytes': len(payload),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('preset', choices=PRESETS)
    parser.add_argument('--save-png', action='store_true', help='save this profile PNG for optional inspection')
    args = parser.parse_args()
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    started = time.perf_counter()
    before = file_state(SOURCE)
    source, icc_converted = decode_photo(SOURCE)
    decode_seconds = time.perf_counter() - started
    assert source.dtype == np.uint8 and source.ndim == 3 and source.shape[2] == 3
    assert source.shape[:2] == (6144, 8192), f'unexpected decoded dimensions: {source.shape}'
    source_hash = array_sha256(source)
    film_style_sha256 = hashlib.sha256((ROOT / 'src/film_style.py').read_bytes()).hexdigest()
    plan = analyze_style(source, args.preset)

    zero_start = time.perf_counter()
    _, zero = compose(source, plan, style_strength=0)
    zero_array_equal = np.array_equal(zero, source)
    assert zero_array_equal, 'style_strength=0 did not return the exact source pixels'
    zero_payload = encode_png(zero)
    zero_png = verify_png(zero_payload, source, 'style_strength=0')
    zero_seconds = time.perf_counter() - zero_start
    del zero, zero_payload

    style_start = time.perf_counter()
    metadata, styled = compose(source, plan, style_strength=1)
    compose_seconds = time.perf_counter() - style_start
    assert metadata['version'] == VERSION and metadata['preset'] == args.preset
    source_black = np.all(source == 0, axis=-1)
    output_black = np.all(styled == 0, axis=-1)
    source_full = source == 255
    output_full = styled == 255
    new_black_positions = int(np.count_nonzero(output_black & ~source_black))
    new_black_channels = int(np.count_nonzero((styled == 0) & (source != 0)))
    new_full_channels = int(np.count_nonzero(output_full & ~source_full))
        assert new_black_positions == 0 and new_black_channels == 0
    assert new_full_channels == 0

    encode_start = time.perf_counter()
    payload = encode_png(styled)
    styled_png = verify_png(payload, styled, 'style_strength=1')
    encode_decode_seconds = time.perf_counter() - encode_start
    source_after = file_state(SOURCE)
    assert source_after == before, 'input file changed during verification'

    OUT.mkdir(parents=True, exist_ok=True)
    saved_png = None
    if args.save_png:
        saved_png = OUT / f'ahmet-50mp--{args.preset}--film-style-v2.png'
        saved_png.write_bytes(payload)

    receipt = {
        'schema_version': 1,
        'scope': 'single real 50.33 MP JPEG; native-resolution film-style-v2 integrity check only',
        'preset': args.preset,
        'film_style_version': VERSION,
        'film_style_source_sha256': film_style_sha256,
        'source_path': str(SOURCE.relative_to(ROOT)),
        'source_file_before': before, 'source_file_after': source_after,
        'source_unchanged': source_after == before,
        'decoded_icc_converted_to_srgb': bool(icc_converted),
        'decoded_size': [int(source.shape[1]), int(source.shape[0])],
        'source_pixels_sha256': source_hash,
        'zero_strength': {'array_exact_source': zero_array_equal, 'png_roundtrip': zero_png,
                          'elapsed_seconds': zero_seconds},
        'styled': {'metadata_output_sha256': metadata['output_sha256'],
                   'style_strength': metadata['style_strength'],
                   'png_roundtrip': styled_png,
                   'new_black_positions': new_black_positions,
                   'new_black_channels': new_black_channels,
                   'new_full_channels': new_full_channels,
                   'elapsed_compose_seconds': compose_seconds,
                   'elapsed_encode_decode_seconds': encode_decode_seconds,
                   'saved_png': str(saved_png.relative_to(ROOT)) if saved_png else None},
        'elapsed_decode_seconds': decode_seconds,
        'elapsed_total_seconds': time.perf_counter() - started,
        'process_peak_rss': peak_rss(),
    }
    receipt_path = OUT / f'{args.preset}.json'
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
