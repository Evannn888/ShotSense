#!/usr/bin/env python3
"""Read-only verification for one ShotSense Automatic film-style export set."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pixel_sha(rgb: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(rgb)).cast('B')).hexdigest()


def nested_value(value, key):
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            found = nested_value(child, key)
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for child in value:
            found = nested_value(child, key)
            if found is not None:
                return found
    return None


def endpoint_device_metadata(endpoint: dict) -> dict:
    natural_color = endpoint.get('natural_color')
    if natural_color is None:
        return {'requested_device': None, 'actual_device': None}
    return {'requested_device': nested_value(natural_color, 'requested_device'),
            'actual_device': nested_value(natural_color, 'device')}


def automatic_technical_endpoint(source_path: Path, manifest: dict):
    """Regenerate the Automatic endpoint selected by the downloaded export metadata."""
    from src.automatic_color import VERSION as AUTO_COLOR_VERSION, process_photo as process_auto_color
    from src.color_lighting_candidate import VERSION as COLOR_LIGHTING_VERSION, process_photo as process_lighting
    from src.lut_natural import process_jpeg

    workflow = manifest.get('automatic_workflow') or {}
    endpoint = manifest.get('technical_endpoint') or {}
    backend = workflow.get('backend')
    technical_version = endpoint.get('processing_version')
    recorded_device = endpoint_device_metadata(endpoint)
    # Image-Adaptive-3DLUT results can differ by one code value across CPU and
    # CUDA kernels. Recreate the requested runtime selected during the browser
    # export; if the same actual device is unavailable, later pixel/hash checks
    # fail instead of silently accepting a different endpoint.
    requested = recorded_device.get('requested_device')
    actual = recorded_device.get('actual_device')
    if requested in ('cpu', 'cuda', 'auto'):
        os.environ['SHOTSENSE_DEVICE'] = requested
    elif isinstance(actual, str) and actual.startswith('cuda'):
        os.environ['SHOTSENSE_DEVICE'] = 'cuda'
    elif actual == 'cpu':
        os.environ['SHOTSENSE_DEVICE'] = 'cpu'
    if backend == COLOR_LIGHTING_VERSION or technical_version == COLOR_LIGHTING_VERSION:
        result, arrays = process_lighting(source_path)
    elif backend == AUTO_COLOR_VERSION or technical_version == AUTO_COLOR_VERSION:
        result, arrays = process_auto_color(source_path)
    else:
        # Current default Automatic rendered-photo processing uses the protected
        # natural-color endpoint. Older scene-aware versions identify themselves
        # by their processing version and use this exact module's scene/WB branch.
        scene_aware = technical_version not in (None, 'natural-adaptive-lut-v2')
        result, arrays = process_jpeg(source_path, scene_aware=scene_aware,
                                      white_balance=scene_aware)
    if result.get('processing_version') != technical_version:
        raise ValueError('Regenerated technical endpoint version differs from JSON: '
                         f"{result.get('processing_version')!r} != {technical_version!r}")
    source = arrays['original']
    technical = arrays['adjusted']
    if technical.shape != source.shape or technical.dtype != np.uint8:
        raise ValueError('Regenerated technical endpoint has invalid dimensions or type')
    replayed_device = endpoint_device_metadata(result)
    if (recorded_device.get('actual_device') is not None
            and replayed_device.get('actual_device') != recorded_device['actual_device']):
        raise ValueError('Automatic endpoint device differs from browser metadata: '
                         f"{replayed_device.get('actual_device')!r} != {recorded_device['actual_device']!r}; "
                         'exact technical-endpoint replay is unavailable on this runtime')
    return result, source, technical, {'recorded': recorded_device, 'replayed': replayed_device,
                                      'requested_for_replay': os.environ.get('SHOTSENSE_DEVICE')}


def verify(source_path: Path, png_path: Path, json_path: Path, jpeg_path: Path | None = None) -> dict:
    from src.film_style import VERSION, PRESETS, analyze_style, compose
    from src.photo_input import decode_photo

    manifest = json.loads(json_path.read_text(encoding='utf-8'))
    style_meta = manifest.get('film_style')
    if not isinstance(style_meta, dict):
        raise ValueError('JSON is missing top-level film_style metadata')
    preset = style_meta.get('preset')
    if preset not in PRESETS:
        raise ValueError(f'Unknown film-style preset: {preset!r}')
    if manifest.get('processing_version') != VERSION or style_meta.get('version') != VERSION:
        raise ValueError('Top-level or nested film-style version does not match the installed implementation')
    if manifest.get('selected_recipe') != preset:
        raise ValueError('Top-level selected_recipe differs from film_style.preset')

    source_bytes = source_path.read_bytes()
    source, _ = decode_photo(source_path)
    source_hash = pixel_sha(source)
    if manifest.get('input_sha256') != sha256(source_bytes):
        raise ValueError('Source file SHA-256 differs from the exported input_sha256')
    if style_meta.get('source_sha256') != source_hash:
        raise ValueError('Decoded source pixel SHA-256 differs from film_style.source_sha256')

    technical_result, technical_source, technical, device_receipt = automatic_technical_endpoint(source_path, manifest)
    if not np.array_equal(technical_source, source):
        raise ValueError('Automatic worker decoded different source pixels from the export checker')
    endpoint_meta = manifest.get('technical_endpoint') or {}
    technical_hash = pixel_sha(technical)
    for field in ('output_sha256', 'adjusted_sha256'):
        declared = endpoint_meta.get(field)
        if declared is not None and declared != technical_hash:
            raise ValueError(f'Regenerated technical endpoint differs from technical_endpoint.{field}')

    technical_version = endpoint_meta.get('processing_version')
    plan = analyze_style(source, preset, technical_base=technical,
                         technical_version=technical_version)
    technical_strength = float(style_meta['technical_strength'])
    style_strength = float(style_meta['style_strength'])
    expected_meta, expected = compose(
        source, plan, technical_base=technical, technical_version=technical_version,
        technical_strength=technical_strength, style_strength=style_strength)
    if style_meta.get('plan_sha256') != expected_meta['plan_sha256']:
        raise ValueError('Film-style plan hash differs from recomposition')
    if style_meta.get('output_sha256') != pixel_sha(expected):
        raise ValueError('JSON film-style output hash differs from recomposed pixels')
    if manifest.get('output_sha256') != pixel_sha(expected) or manifest.get('adjusted_sha256') != pixel_sha(expected):
        raise ValueError('Top-level output hashes differ from recomposed pixels')

    png_bytes = png_path.read_bytes()
    with Image.open(png_path) as image:
        if image.format != 'PNG' or image.mode not in ('RGB', 'RGBA'):
            raise ValueError('Downloaded PNG is not an RGB/RGBA PNG')
        png_pixels = np.asarray(image.convert('RGB'))
    if png_pixels.shape != expected.shape or not np.array_equal(png_pixels, expected):
        raise ValueError('Downloaded PNG pixels do not exactly match source-bound recomposition')
    if (manifest.get('export') or {}).get('output_png_sha256') != sha256(png_bytes):
        raise ValueError('JSON export PNG SHA-256 differs from downloaded PNG bytes')

    report = {
        'status': 'passed',
        'source': str(source_path.resolve()),
        'source_file_sha256': sha256(source_bytes),
        'source_pixel_sha256': source_hash,
        'source_size': [int(source.shape[1]), int(source.shape[0])],
        'technical_version': technical_version,
        'technical_pixel_sha256': technical_hash,
        'technical_device_replay': device_receipt,
        'film_style_version': VERSION,
        'preset': preset,
        'technical_strength': technical_strength,
        'style_strength': style_strength,
        'output_pixel_sha256': pixel_sha(expected),
        'png_byte_sha256': sha256(png_bytes),
        'json_byte_sha256': sha256(json_path.read_bytes()),
        'png_exact_pixel_match': True,
    }
    if jpeg_path is None:
        report['jpeg_validation'] = 'not_provided'
    else:
        with Image.open(jpeg_path) as image:
            if image.format != 'JPEG':
                raise ValueError('Downloaded share image is not JPEG')
            if image.size != (expected.shape[1], expected.shape[0]):
                raise ValueError('Downloaded JPEG dimensions differ from the native source dimensions')
            icc = image.info.get('icc_profile')
            if not icc:
                raise ValueError('Downloaded JPEG is missing its ICC color profile')
            jpeg_pixels = np.asarray(image.convert('RGB'))
        error = np.abs(jpeg_pixels.astype(np.int16) - expected.astype(np.int16))
        report.update({
            'jpeg_validation': 'passed',
            'jpeg_byte_sha256': sha256(jpeg_path.read_bytes()),
            'jpeg_native_dimensions': [int(jpeg_pixels.shape[1]), int(jpeg_pixels.shape[0])],
            'jpeg_icc_profile_bytes': len(icc),
            'jpeg_lossy_pixel_error': {'mean_abs_code_value': float(error.mean()),
                                       'max_abs_code_value': int(error.max())},
            'jpeg_lossy_exact_match_required': False,
        })
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--png', required=True, type=Path)
    parser.add_argument('--jpeg', type=Path, help='Optional downloaded JPEG for ICC/native-size checks')
    parser.add_argument('--json', required=True, type=Path)
    parser.add_argument('--report', type=Path, help='Optional path for the verification receipt JSON')
    args = parser.parse_args(argv)
    report = verify(args.source, args.png, args.json, args.jpeg)
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.report:
        args.report.write_text(encoded, encoding='utf-8')
    print(encoded, end='')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'Film-style export verification failed: {error}', file=sys.stderr)
        raise SystemExit(1)
