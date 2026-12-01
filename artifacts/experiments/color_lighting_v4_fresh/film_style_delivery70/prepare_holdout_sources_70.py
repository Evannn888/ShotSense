"""Generate source-only held-out contact sheets after an approved final freeze.

This intentionally has no candidate/model/evaluation import. It opens held-out
photos only after the root-authored approval receipt has been verified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DELIVERY_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / 'artifacts/experiments/color_lighting_v4_fresh/acquisition/frozen_manifest.json'
FREEZE_PATH = DELIVERY_DIR / 'delivery70_freeze.json'
DEFAULT_AUTH = DELIVERY_DIR / 'heldout_source_review_authorization.json'
DEFAULT_OUT = DELIVERY_DIR / 'heldout_source_review'
CATEGORY_ORDER = ('portrait_skin', 'indoor_mixedlight', 'backlight_highcontrast',
                  'landscape_flatlight', 'sunset_warmintent', 'night_dimintent')


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pixel_sha(rgb: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(rgb)).cast('B')).hexdigest()


def candidate_code_sha() -> str:
    return sha256((ROOT / 'src/film_style.py').read_bytes())


def validate_freeze_receipt(receipt_path: Path, manifest_sha: str) -> dict:
    """Require the shared harness authorization for this exact frozen candidate."""
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    candidate_freeze_bytes = FREEZE_PATH.read_bytes()
    candidate_freeze_sha = sha256(candidate_freeze_bytes)
    candidate_freeze = json.loads(candidate_freeze_bytes)
    candidate = candidate_freeze.get('candidate', candidate_freeze)
    if (candidate_freeze.get('delivery_version') != 'film-style-v2-style70'
            or candidate_freeze.get('style_strength') != 0.7
            or candidate_freeze.get('technical_strength') != 0.0
            or candidate_freeze.get('scope', {}).get('heldout_access_authorized') is not False):
        raise ValueError('Source-only review requires the frozen 70% delivery configuration')
    if receipt.get('authorized_for_source_only_review') is not True:
        raise ValueError('Held-out source access requires authorized_for_source_only_review=true')
    if receipt.get('candidate_freeze_sha256') != candidate_freeze_sha:
        raise ValueError('Authorization receipt is not bound to the current delivery70_freeze.json')
    if candidate_freeze.get('manifest_sha256') != manifest_sha:
        raise ValueError('Delivery freeze is not bound to the current frozen source manifest')
    if candidate.get('core_sha256') != candidate_code_sha():
        raise ValueError('Candidate freeze is not bound to current src/film_style.py bytes')
    frozen_files = candidate_freeze.get('frozen_evaluation_files', {})
    current_files = {
        rel: ROOT / rel for rel in frozen_files
    }
    if any(not path.is_file() or frozen_files.get(relative) != sha256(path.read_bytes())
           for relative, path in current_files.items()):
        raise ValueError('Evaluation/source-review code differs from candidate_freeze.json')
    for relative, digest in candidate.get('render_decode_helper_sha256', {}).items():
        helper = ROOT / relative
        if not helper.is_file() or sha256(helper.read_bytes()) != digest:
            raise ValueError(f'Candidate render/decode helper changed: {relative}')
    for field, relative in (('app_sha256', 'app/streamlit_app.py'),
                            ('ui_test_sha256', 'tests/test_photo_delivery_stage.py')):
        if sha256((ROOT / relative).read_bytes()) != candidate_freeze.get(field):
            raise ValueError(f'Frozen application/UI test changed: {relative}')
    if candidate.get('focused_contract_test_sha256') != sha256((ROOT / 'tests/test_film_style.py').read_bytes()):
        raise ValueError('Focused style contract tests differ from candidate_freeze.json')
    for field, relative in (
        ('current_default_equivalence_dev_sha256', 'current_default_equivalence_dev.json'),
        ('focused_contract_test_receipt_sha256', 'test_receipt.xml'),
        ('gamut_ramp_audit_receipt_sha256', 'color_patch_hue_check.json'),
    ):
        evidence = ROOT / 'artifacts/experiments/color_lighting_v4_fresh/film_style_v2' / relative
        if not evidence.is_file() or candidate.get(field) != sha256(evidence.read_bytes()):
            raise ValueError(f'Frozen candidate evidence differs: {relative}')
    if (candidate_freeze.get('style_strength') != 0.7
            or candidate_freeze.get('technical_strength') != 0.0):
        raise ValueError('Source-review authorization is not bound to the 70% delivery freeze')
    from src.film_style import VERSION
    if candidate.get('version') != VERSION:
        raise ValueError('Candidate freeze version differs from the installed film-style version')
    return {'authorization': receipt, 'authorization_path': str(receipt_path.resolve()),
            'authorization_sha256': sha256(receipt_path.read_bytes()),
            'candidate_freeze': candidate_freeze, 'candidate': candidate,
            'candidate_freeze_path': str(FREEZE_PATH.resolve()),
            'candidate_freeze_sha256': candidate_freeze_sha}


def load_font(size: int):
    candidates = ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                  '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf')
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def decode_contact_sheet_source(row: dict) -> Image.Image:
    """Return the same oriented, sRGB source pixels used by production routes."""
    from src.photo_input import decode_photo

    source_path = (ROOT / row['local_path']).resolve()
    if not source_path.is_relative_to(ROOT):
        raise ValueError(f"Contact-sheet source path escapes repository: {row.get('id')}")
    rgb, _has_icc = decode_photo(source_path)
    dimensions = [int(rgb.shape[1]), int(rgb.shape[0])]
    if row.get('actual_dimensions_px') and dimensions != list(row['actual_dimensions_px']):
        raise ValueError(f"Contact-sheet dimensions differ from decoded source for {row.get('id')}")
    return Image.fromarray(rgb, mode='RGB')


def draw_category_sheet(category: str, rows: list[dict], output: Path) -> None:
    width, cell_w, cell_h, image_h = 1600, 800, 570, 430
    header_h, footer_h = 40, 100
    sheet = Image.new('RGB', (width, 2 * cell_h), 'white')
    draw = ImageDraw.Draw(sheet)
    title_font, label_font, footer_font = load_font(26), load_font(18), load_font(14)
    draw.text((20, 8), f'{category} · source-only originals · no candidate outputs',
              fill='black', font=title_font)
    for index, row in enumerate(rows):
        x, y = (index % 2) * cell_w, header_h + (index // 2) * cell_h
        photo_id = str(row.get('id') or 'Unknown photo')
        artist = str(row.get('artist') or 'Unknown artist')
        license_name = str(row.get('license') or 'License not reported')
        title = str(row.get('title') or row.get('id') or 'Untitled')
        draw.rectangle((x, y, x + cell_w - 1, y + cell_h - 1), outline='#777777', width=1)
        draw.text((x + 12, y + 7), f"{photo_id} · {row['actual_dimensions_px'][0]}×{row['actual_dimensions_px'][1]}",
                  fill='black', font=label_font)
        photo = decode_contact_sheet_source(row)
        thumb = ImageOps.contain(photo, (cell_w - 28, image_h), method=Image.Resampling.LANCZOS)
        px = x + (cell_w - thumb.width) // 2
        py = y + header_h + (image_h - thumb.height) // 2
        sheet.paste(thumb, (px, py))
        draw.text((x + 12, y + cell_h - footer_h + 3),
                  f'Author: {artist} · License: {license_name}',
                  fill='black', font=footer_font)
        draw.text((x + 12, y + cell_h - 25), title[:110],
                  fill='#333333', font=footer_font)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, format='JPEG', quality=94, subsampling=0, optimize=True)


def prepare(receipt_path: Path, output_dir: Path) -> dict:
    from src.photo_input import decode_photo

    manifest_bytes = MANIFEST_PATH.read_bytes()
    manifest_sha = sha256(manifest_bytes)
    freeze = json.loads(manifest_bytes)
    if freeze.get('freeze_status') != 'frozen':
        raise ValueError('Acquisition manifest is not frozen')
    freeze_receipts = validate_freeze_receipt(receipt_path, manifest_sha)
    rows = [row for row in freeze.get('photos', []) if row.get('split') == 'heldout']
    if len(rows) != 24:
        raise ValueError(f'Expected 24 held-out source records, found {len(rows)}')
    categories = {category: [row for row in rows if row.get('category') == category]
                  for category in CATEGORY_ORDER}
    if set(row.get('category') for row in rows) != set(CATEGORY_ORDER):
        raise ValueError('Held-out records do not match the six frozen categories')
    if any(len(group) != 4 for group in categories.values()):
        raise ValueError('Expected four held-out originals in each source category')
    if output_dir.exists():
        raise FileExistsError('Refusing to overwrite an existing source-only held-out review directory')

    # No held-out image is decoded or opened before both freeze checks and the
    # one-time output-directory guard above succeed.
    source_records = []
    for category in CATEGORY_ORDER:
        for entry in categories[category]:
            relative = entry.get('local_path') or entry.get('path')
            source_path = (ROOT / relative).resolve()
            if not source_path.is_relative_to(ROOT):
                raise ValueError(f"Source path escapes repository: {entry.get('id')}")
            raw = source_path.read_bytes()
            if sha256(raw) != entry.get('sha256'):
                raise ValueError(f"Source bytes differ from frozen hash for {entry.get('id')}")
            rgb, has_icc = decode_photo(source_path)
            actual_dimensions = [int(rgb.shape[1]), int(rgb.shape[0])]
            declared_dimensions = entry.get('actual_dimensions_px') or entry.get('source_dimensions_px')
            if declared_dimensions and actual_dimensions != list(declared_dimensions):
                raise ValueError(f"Decoded dimensions differ from acquisition metadata for {entry.get('id')}")
            source_records.append({
                'id': entry['id'], 'category': category, 'split': 'heldout',
                'local_path': str(source_path.relative_to(ROOT)),
                'source_sha256': sha256(raw), 'source_bytes': len(raw),
                'decoded_rgb_sha256': pixel_sha(rgb), 'actual_dimensions_px': actual_dimensions,
                'embedded_icc_converted_to_srgb': bool(has_icc),
                'title': entry.get('title'), 'artist': entry.get('artist'),
                'page_url': entry.get('page_url'), 'file_url': entry.get('file_url'),
                'license': entry.get('license'), 'license_url': entry.get('license_url'),
                'attribution': entry.get('attribution'), 'source_group': entry.get('source_group'),
                'source_rendering_uncertainty': entry.get('source_rendering_uncertainty'),
                'contact_sheet': f'originals-{CATEGORY_ORDER.index(category) + 1:02d}.jpg',
            })

    output_dir.mkdir(parents=True, exist_ok=False)
    sheets = []
    for number, category in enumerate(CATEGORY_ORDER, start=1):
        path = output_dir / f'originals-{number:02d}.jpg'
        category_rows = [row for row in source_records if row['category'] == category]
        draw_category_sheet(category, category_rows, path)
        sheets.append({'category': category, 'path': path.name,
                       'sha256': sha256(path.read_bytes()), 'photos': [r['id'] for r in category_rows]})

    inventory = {
        'scope': 'held-out original sources only; no candidate output, inference, scoring, or tuning',
        'candidate_freeze': freeze_receipts['candidate_freeze_path'],
        'candidate_freeze_sha256': freeze_receipts['candidate_freeze_sha256'],
        'authorization_receipt': freeze_receipts['authorization_path'],
        'authorization_sha256': freeze_receipts['authorization_sha256'],
        'candidate_version': freeze_receipts['candidate'].get('version'),
        'candidate_core_sha256': freeze_receipts['candidate'].get('core_sha256'),
        'frozen_manifest': str(MANIFEST_PATH.relative_to(ROOT)),
        'frozen_manifest_sha256': manifest_sha,
        'count': len(source_records), 'category_counts': {key: len(value) for key, value in categories.items()},
        'contact_sheets': sheets, 'sources': source_records,
        'created_unix': time.time(),
    }
    inventory_path = output_dir / 'source_inventory.json'
    inventory_path.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    review_path = output_dir / 'parent_review_template.csv'
    with review_path.open('x', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(['photo_id', 'category', 'source_eligibility', 'subject_type',
                         'color_or_grayscale', 'reviewer', 'confidence', 'notes'])
        for row in source_records:
            writer.writerow([row['id'], row['category'], '', '', '', '', '', ''])
    attribution_rows = []
    for row in source_records:
        attribution_rows.append({key: row.get(key) for key in
                                 ('id', 'title', 'artist', 'page_url', 'file_url', 'license',
                                  'license_url', 'attribution', 'source_sha256', 'source_bytes')})
    (output_dir / 'attribution.json').write_text(
        json.dumps(attribution_rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    source_review_freeze = {
        'schema_version': 1,
        'scope': 'heldout source-only review; no candidate output, inference, scoring, or tuning',
        'candidate_freeze_sha256': freeze_receipts['candidate_freeze_sha256'],
        'authorization_sha256': freeze_receipts['authorization_sha256'],
        'manifest_sha256': manifest_sha,
        'candidate_version': freeze_receipts['candidate'].get('version'),
        'candidate_core_sha256': freeze_receipts['candidate'].get('core_sha256'),
        'source_inventory_sha256': sha256(inventory_path.read_bytes()),
        'review_template': review_path.name,
        'count': len(source_records), 'category_counts': inventory['category_counts'],
        'sources': [{'id': row['id'], 'category': row['category'],
                     'local_path': row['local_path'],
                     'source_sha256': row['source_sha256'],
                     'decoded_rgb_sha256': row['decoded_rgb_sha256'],
                     'actual_dimensions_px': row['actual_dimensions_px']}
                    for row in source_records],
        'contact_sheets': sheets,
    }
    (output_dir / 'source_review_freeze.json').write_text(
        json.dumps(source_review_freeze, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8')
    return {'status': 'prepared', 'output_dir': str(output_dir.resolve()),
            'count': len(source_records), 'sheets': [row['path'] for row in sheets],
            'manifest_sha256': manifest_sha,
            'candidate_version': source_review_freeze['candidate_version']}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authorization-receipt', type=Path, default=DEFAULT_AUTH,
                        help='Root-authored heldout_source_review_authorization.json')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    result = prepare(args.authorization_receipt, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
