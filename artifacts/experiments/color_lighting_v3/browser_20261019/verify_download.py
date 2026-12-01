#!/usr/bin/env python3
"""Verify a downloaded ShotSense candidate PNG/JSON against a frozen fixture."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
MANIFEST = json.loads((HERE / 'fixtures.json').read_text())
FIXTURES = {row['id']: row for row in MANIFEST['fixtures']}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture', required=True, choices=sorted(FIXTURES))
    parser.add_argument('--png', required=True, type=Path)
    parser.add_argument('--json', required=True, type=Path)
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    fixture = FIXTURES[args.fixture]
    source = PROJECT / fixture['path']
    for path, limit in ((source, 256 * 1024 * 1024), (args.png, 256 * 1024 * 1024),
                        (args.json, 4 * 1024 * 1024)):
        if not path.is_file() or path.stat().st_size > limit:
            raise SystemExit(f'missing file or exceeds size limit: {path}')
    source_bytes, png_bytes, json_bytes = source.read_bytes(), args.png.read_bytes(), args.json.read_bytes()
    if sha256(source_bytes) != fixture['file_sha256']:
        raise SystemExit('fixture source file hash does not match frozen record')
    metadata = json.loads(json_bytes)
    export = metadata.get('export')
    if not isinstance(export, dict):
        raise SystemExit('download JSON has no export metadata')
    with Image.open(source) as image:
        source_rgb = np.asarray(image.convert('RGB'))
    with Image.open(args.png) as image:
        image.load()
        if image.format != 'PNG':
            raise SystemExit('download is not a PNG')
        output_rgb = np.asarray(image.convert('RGB'))
    expected_size = [int(output_rgb.shape[1]), int(output_rgb.shape[0])]
    if output_rgb.shape[:2] != source_rgb.shape[:2]:
        raise SystemExit('PNG dimensions differ from fixture')
    if export.get('size') != expected_size or not export.get('full_resolution'):
        raise SystemExit('export dimensions/full-resolution metadata mismatch')
    png_sha = sha256(png_bytes)
    if export.get('output_png_sha256') != png_sha:
        raise SystemExit('JSON output_png_sha256 does not match downloaded PNG')
    if metadata.get('input_sha256') != fixture['file_sha256']:
        raise SystemExit('JSON input_sha256 does not identify the uploaded fixture')
    if metadata.get('processing_version') != fixture['candidate_version']:
        raise SystemExit('JSON processing_version is not the frozen candidate')
    if metadata.get('input_status') != 'experimental_color_lighting':
        raise SystemExit('JSON input_status is not the color/lighting candidate')
    if not isinstance(metadata.get('color_strength'), (int, float)) or not isinstance(metadata.get('lighting_strength'), (int, float)):
        raise SystemExit('JSON does not record both independent strengths')
    identity_pixels = None
    if export.get('strength') == 0:
        identity_pixels = bool(np.array_equal(output_rgb, source_rgb))
        if not identity_pixels:
            raise SystemExit('overall strength is zero but PNG pixels differ from decoded source')
    receipt = {
        'fixture': args.fixture,
        'fixture_source': str(source),
        'fixture_file_sha256': sha256(source_bytes),
        'input_sha256_matches_fixture': True,
        'processing_version': metadata['processing_version'],
        'color_strength': metadata['color_strength'],
        'lighting_strength': metadata['lighting_strength'],
        'overall_strength': export['strength'],
        'png_path': str(args.png.resolve()),
        'png_sha256': png_sha,
        'png_size_px': expected_size,
        'json_path': str(args.json.resolve()),
        'json_sha256': sha256(json_bytes),
        'json_output_hash_matches_png': True,
        'source_pixel_identity_at_zero_strength': identity_pixels,
    }
    rendered = json.dumps(receipt, indent=2) + '\n'
    if args.receipt:
        args.receipt.write_text(rendered)
    print(rendered, end='')


if __name__ == '__main__':
    main()
