"""Prepare a held-out originals-only review after explicit parent gate.

This script is not run during development evaluation. It refuses to resolve or
open any held-out source until an authorization receipt binds the final v2
candidate freeze hash.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT = HERE / 'film_style_v2' / 'heldout_source_review'
MANIFEST = HERE / 'acquisition' / 'frozen_manifest.json'
CANDIDATE_FREEZE = HERE / 'film_style_v2' / 'candidate_freeze.json'
AUTHORIZATION = HERE / 'film_style_v2' / 'heldout_source_review_authorization.json'
EXPECTED_MANIFEST = '55e1f952b7dec54928e8132f494ea33ce70b8066ae875d09fa4555c72c5b5272'
REVIEW_VALUES = ('already good', 'needs improvement', 'intentional', 'uncertain')
CATEGORY_ORDER = ('portrait_skin', 'indoor_mixedlight', 'backlight_highcontrast',
                  'landscape_flatlight', 'sunset_warmintent', 'night_dimintent')


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def source_path(row) -> Path:
    value = row.get('path') or row.get('local_path') or row.get('source')
    if not isinstance(value, str):
        raise ValueError('Held-out source lacks a path')
    path = Path(value)
    path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    allowed = ((ROOT / 'data/color_lighting_fresh_v4/originals').resolve(),
               (ROOT / 'data/color_lighting_fresh_v4/alternate_indoor_backlight').resolve())
    if not any(os.path.commonpath((str(parent), str(path))) == str(parent) for parent in allowed):
        raise ValueError('Held-out path escaped designated project data roots')
    return path


def read_authorized_rows():
    # These checks happen before the frozen manifest or held-out paths are read.
    if not CANDIDATE_FREEZE.is_file() or not AUTHORIZATION.is_file():
        raise RuntimeError('Missing final candidate freeze or parent source-review authorization; no held-out files accessed')
    freeze_hash = sha_file(CANDIDATE_FREEZE)
    freeze = json.loads(CANDIDATE_FREEZE.read_text(encoding='utf-8'))
    authorization = json.loads(AUTHORIZATION.read_text(encoding='utf-8'))
    if authorization.get('authorized_for_source_only_review') is not True:
        raise RuntimeError('Parent has not authorized held-out source-only review')
    if authorization.get('candidate_freeze_sha256') != freeze_hash:
        raise RuntimeError('Source-review authorization does not bind the exact candidate freeze')
    if freeze.get('candidate', {}).get('version') != 'film-style-v2':
        raise RuntimeError('Held-out review requires the frozen v2 candidate')
    if sha_file(MANIFEST) != EXPECTED_MANIFEST:
        raise RuntimeError('Frozen source manifest has changed')
    rows = json.loads(MANIFEST.read_text(encoding='utf-8'))
    rows = rows.get('photos', rows.get('images', rows.get('entries')))
    if not isinstance(rows, list):
        raise RuntimeError('Frozen manifest has no image rows')
    heldout = []
    for row in rows:
        split = str(row.get('split', row.get('partition', ''))).lower()
        if split in ('holdout', 'heldout', 'held-out', 'test', 'acceptance'):
            photo_id = row.get('id') or row.get('photo_id')
            heldout.append(dict(row, id=photo_id))
        elif split not in ('dev', 'development', 'train-dev'):
            raise RuntimeError('Unexpected partition in frozen manifest')
    if len(heldout) != 24 or len({r['id'] for r in heldout}) != 24:
        raise RuntimeError('Expected 24 unique held-out manifest rows')
    if {r.get('category') for r in heldout} != set(CATEGORY_ORDER):
        raise RuntimeError('Unexpected held-out category set')
    if OUT.exists():
        raise RuntimeError('Held-out source-review output already exists; repeated source peeking is prohibited')
    return heldout, freeze_hash


def main():
    rows, candidate_hash = read_authorized_rows()
    from src.photo_input import decode_photo

    OUT.mkdir(parents=True, exist_ok=False)
    contact_dir = OUT / 'source_only'
    contact_dir.mkdir()
    decoded = []
    for row in rows:
        path = source_path(row)
        source_hash = sha_file(path)
        expected = row.get('sha256') or row.get('source_sha256')
        if source_hash != expected:
            raise RuntimeError(f'Frozen held-out source hash mismatch: {row["id"]}')
        pixels, profile = decode_photo(path)
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
            raise RuntimeError(f'Production decoder contract failed: {row["id"]}')
        decoded.append({'row': row, 'pixels': pixels, 'path': path,
                        'source_sha256': source_hash, 'profile_present': bool(profile)})

    sheets = []
    for page_index in range(6):
        page = decoded[page_index * 4:(page_index + 1) * 4]
        thumbs = []
        for item in page:
            image = Image.fromarray(item['pixels'], 'RGB')
            image.thumbnail((760, 620), Image.Resampling.LANCZOS)
            thumbs.append(image)
        cell_w, cell_h = 800, 390
        sheet = Image.new('RGB', (cell_w * 2, cell_h * 2), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, (item, thumb) in enumerate(zip(page, thumbs)):
            x, y = (i % 2) * cell_w, (i // 2) * cell_h
            label = f"{item['row']['id']} · {item['row'].get('category')}"
            draw.text((x + 6, y + 5), label, fill='black')
            sheet.paste(thumb, (x + (cell_w - thumb.width) // 2, y + 32))
        path = contact_dir / f'heldout-originals-{page_index + 1:02d}.jpg'
        sheet.save(path, quality=93, subsampling=0)
        sheets.append(str(path.relative_to(HERE)))

    csv_path = OUT / 'parent_review_template.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            'photo_id', 'category', 'original_assessment', 'reviewer', 'confidence', 'notes'))
        writer.writeheader()
        for item in decoded:
            writer.writerow({'photo_id': item['row']['id'], 'category': item['row'].get('category')})
    freeze = {
        'schema_version': 1,
        'scope': 'held-out originals-only source review; no model output generated',
        'candidate_freeze_sha256': candidate_hash,
        'manifest_sha256': sha_file(MANIFEST),
        'count': len(decoded),
        'source_hashes': {item['row']['id']: item['source_sha256'] for item in decoded},
        'native_dimensions': {item['row']['id']: [int(item['pixels'].shape[1]), int(item['pixels'].shape[0])] for item in decoded},
        'embedded_profile_present': {item['row']['id']: item['profile_present'] for item in decoded},
        'contact_sheets': sheets,
        'parent_review_template': str(csv_path.relative_to(HERE)),
        'created_unix': time.time(),
        'outputs_visible_to_reviewer': False,
    }
    (OUT / 'source_review_freeze.json').write_text(json.dumps(freeze, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print('Prepared 24 held-out original-only reviews; model outputs remain hidden.')


if __name__ == '__main__':
    main()
