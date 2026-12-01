"""Build the labeled delivery-70 gallery only after the root review receipt."""
from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path
from urllib.parse import quote, urlparse

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
RUN = HERE / 'heldout_run'
REVIEW = HERE / 'heldout_source_review'
FREEZE = HERE / 'delivery70_freeze.json'
REVIEW_RECEIPT = HERE / 'heldout_visual_review_receipt.json'
MANIFEST = HERE.parent / 'acquisition' / 'frozen_manifest.json'
PRESETS = ('warm_film', 'clean_film', 'teal_orange')
LABELS = ('original', 'current_default') + PRESETS


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_link(value):
    if not isinstance(value, str):
        return None
    parsed = urlparse(value)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        return None
    return html.escape(value, quote=True)


def local_image(path_text: str) -> str:
    path = (RUN / path_text).resolve()
    if not path.is_relative_to(RUN.resolve()) or not path.is_file():
        raise ValueError('Gallery image is missing or escaped heldout_run')
    return quote(path.relative_to(HERE).as_posix(), safe='/')


def main():
    if not all(p.is_file() for p in (FREEZE, REVIEW_RECEIPT, RUN / 'run_receipt.json',
                                      REVIEW / 'source_review_freeze.json', REVIEW / 'attribution.json')):
        raise RuntimeError('Delivery freeze, completed inference/source review, attribution, and root review receipt are required')
    freeze_hash = sha(FREEZE)
    run_receipt_path = RUN / 'run_receipt.json'
    run_receipt = json.loads(run_receipt_path.read_text(encoding='utf-8'))
    review_receipt = json.loads(REVIEW_RECEIPT.read_text(encoding='utf-8'))
    source_freeze = json.loads((REVIEW / 'source_review_freeze.json').read_text(encoding='utf-8'))
    if (run_receipt.get('delivery_freeze_sha256') != freeze_hash
            or run_receipt.get('style_strength') != 0.7
            or run_receipt.get('technical_strength') != 0.0):
        raise RuntimeError('Held-out delivery run does not match the frozen 70% dose')
    if review_receipt.get('review_completed') is not True:
        raise RuntimeError('Root has not completed the held-out visual review')
    if review_receipt.get('delivery_freeze_sha256') != freeze_hash:
        raise RuntimeError('Visual review receipt does not bind this delivery freeze')
    if review_receipt.get('run_receipt_sha256') != sha(run_receipt_path):
        raise RuntimeError('Visual review receipt does not bind the completed held-out run')
    if source_freeze.get('candidate_freeze_sha256') != freeze_hash:
        raise RuntimeError('Held-out originals review is bound to another delivery freeze')
    if sha(MANIFEST) != run_receipt.get('manifest_sha256'):
        raise RuntimeError('Frozen acquisition manifest changed after delivery inference')

    source_review_rows = {}
    with (REVIEW / 'parent_review_template.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            source_review_rows[row['photo_id']] = row
    attribution = {row['id']: row for row in json.loads((REVIEW / 'attribution.json').read_text(encoding='utf-8'))}
    sections = []
    for photo_id in run_receipt.get('photo_ids', []):
        record_path = RUN / 'engineering' / photo_id / 'record.json'
        record = json.loads(record_path.read_text(encoding='utf-8'))
        source_meta = attribution.get(photo_id, {})
        review = source_review_rows.get(photo_id, {})
        title = html.escape(str(source_meta.get('title') or photo_id))
        artist = html.escape(str(source_meta.get('artist') or 'Unknown'))
        license_name = html.escape(str(source_meta.get('license') or 'License not reported'))
        source_url, license_url = safe_link(source_meta.get('page_url')), safe_link(source_meta.get('license_url'))
        credit = f'<span>{artist}; {license_name}</span>'
        if source_url:
            credit += f' · <a rel="noopener" href="{source_url}">source</a>'
        if license_url:
            credit += f' · <a rel="noopener" href="{license_url}">license</a>'
        review_text = ' · '.join(html.escape(str(review.get(k) or '')) for k in
                                 ('source_eligibility', 'subject_type', 'color_or_grayscale') if review.get(k))
        figures = []
        for label in LABELS:
            output = record['outputs'][label]
            src = local_image(output['path'])
            figures.append(f'<figure><img loading="lazy" src="{src}" alt="{html.escape(label, quote=True)}"><figcaption>{html.escape(label)}</figcaption></figure>')
        crop = local_image(record['visuals']['native_center_crop_sheet'])
        overview = local_image(record['visuals']['labeled_overview'])
        sections.append(
            f'<section><h2>{html.escape(photo_id)} — {title}</h2><p>{credit}</p>'
            f'<p>Source review: {review_text}</p><div class="grid">{"".join(figures)}</div>'
            f'<p>Native-pixel crop: <a href="{crop}">center crop</a> · '
            f'<a href="{overview}">engineering overview</a></p></section>')
    html_text = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                 '<title>Film style delivery 70% — held-out review</title>'
                 '<style>body{font:16px system-ui,sans-serif;max-width:1600px;margin:2rem auto;padding:0 1rem;color:#202124}'
                 '.grid{display:grid;grid-template-columns:repeat(5,minmax(180px,1fr));gap:12px}figure{margin:0}img{max-width:100%;height:auto;display:block}figcaption{padding:.3rem;font-size:.9rem}section{border-bottom:1px solid #aaa;padding:1rem 0 2rem}</style>'
                 '<h1>Film-style delivery at 70%</h1><p>Original, current default, and three source-based creative looks. Root review complete; source labels and attribution are shown for final inspection.</p>'
                 + ''.join(sections) + '</html>')
    output = HERE / 'heldout_delivery70_gallery.html'
    if output.exists():
        raise RuntimeError('Refusing to replace an existing delivery gallery')
    output.write_text(html_text, encoding='utf-8')
    print(json.dumps({'gallery': str(output.relative_to(ROOT)), 'sha256': sha(output),
                      'case_count': len(sections), 'delivery_freeze_sha256': freeze_hash}, indent=2))


if __name__ == '__main__':
    import json
    main()
