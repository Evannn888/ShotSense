"""Build a static local comparison gallery from completed development receipts."""
import html
import json
from pathlib import Path
from urllib.parse import quote, urlparse

HERE = Path(__file__).resolve().parent
RECORDS = HERE / 'engineering' / 'records.jsonl'


_ALLOWED_HOSTS = {'commons.wikimedia.org', 'upload.wikimedia.org', 'pexels.com', 'www.pexels.com'}


def verified_link(value):
    parsed = urlparse(str(value or ''))
    host = (parsed.hostname or '').lower()
    trusted = host in _ALLOWED_HOSTS or host.endswith('.pexels.com')
    if parsed.scheme not in ('https', 'http') or not trusted:
        return ''
    return html.escape(str(value), quote=True)


def main():
    if not RECORDS.is_file():
        raise FileNotFoundError('Run the authorized development evaluator first')
    rows = [json.loads(line) for line in RECORDS.read_text().splitlines() if line.strip()]
    sections = []
    for row in rows:
        photo_id = str(row['id'])
        safe_id = html.escape(photo_id)
        category = html.escape(str(row.get('category') or 'uncategorized'))
        cells = []
        for label in ('original', 'current_default', 'automatic_color_v2_1', 'color_lighting_v1'):
            local_file = f'engineering/{quote(photo_id, safe="")}/{label}.png'
            metric = row.get('source_metrics_and_outputs', {}).get(label, {})
            version = html.escape(str(metric.get('processing_version', 'untouched decoded source')))
            image_hash = html.escape(str(metric.get('output_rgb_sha256', metric.get('input_rgb_sha256', 'see receipt'))))
            size = row['native_size']
            cells.append(
                f'<figure><figcaption>{html.escape(label)} · {version}</figcaption>'
                f'<a href="{local_file}"><img src="{local_file}" loading="lazy" '
                f'alt="{safe_id} {html.escape(label)}"></a>'
                f'<small>native {size[0]} × {size[1]} · sha256 {image_hash}</small></figure>')
        overview = '/'.join(quote(part, safe='') for part in row['visuals']['engineering_overview'].split('/'))
        crop = '/'.join(quote(part, safe='') for part in row['visuals']['center_crop_sheet'].split('/'))
        attribution = row.get('source_attribution', {})
        author = html.escape(str(attribution.get('artist_attribution') or 'Artist attribution unavailable'))
        license_name = html.escape(str(attribution.get('license_short') or attribution.get('license_code') or 'License details unavailable'))
        license_url = verified_link(attribution.get('license_url'))
        page_url = verified_link(attribution.get('page_url'))
        license_anchor = (f'<a rel="noopener noreferrer" target="_blank" href="{license_url}">{license_name}</a>'
                          if license_url else license_name)
        page_anchor = (f'<a rel="noopener noreferrer" target="_blank" href="{page_url}">source page</a>'
                       if page_url else 'source page unavailable')
        source_path = html.escape(str(row['source_path']))
        source_hash = html.escape(str(row['source_sha256']))
        section = (
            f'<section id="{safe_id}"><h2>{safe_id} <small>· {category} · fresh development</small></h2>'
            f'<p><a href="{overview}">Open comparison overview</a> · '
            f'<a href="{crop}">Open native 100% crop comparison</a> · '
            f'author: {author} · {license_anchor} · {page_anchor} · file: '
            f'<code>{source_path}</code> · source SHA-256: <code>{source_hash}</code></p>'
            f'<div class="grid">{"".join(cells)}</div></section>')
        sections.append(section)
    page = '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ShotSense fresh color and lighting review</title><style>body{font:16px system-ui,sans-serif;margin:24px;background:#f5f5f3;color:#222}header{max-width:1200px}section{background:white;margin:24px 0;padding:18px;border-radius:10px}h2 small,small{font-weight:400;color:#555}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}figure{margin:0;border:1px solid #ddd;padding:8px}figcaption{font-weight:600;margin-bottom:8px}img{display:block;max-width:100%;height:auto;max-height:78vh;object-fit:contain;background:#ddd}small{display:block;overflow-wrap:anywhere;margin-top:8px}code{overflow-wrap:anywhere}.note{padding:12px;background:#fff3d2;border-radius:8px}</style></head><body><header><h1>Fresh color and lighting comparison</h1><p class="note">24 newly acquired development photos. This gallery shows native-size decoded source and production-worker results. Pixel-change magnitude and unchanged output are descriptive; they do not establish photo quality. Held-out photos are excluded.</p><p>Compare original, current automatic default, automatic-color-v2.1, and color-lighting-candidate-v1. Contact sheets and per-image receipts are linked below.</p></header>''' + ''.join(sections) + '</body></html>'
    (HERE / 'comparison_gallery.html').write_text(page, encoding='utf-8')
    print(HERE / 'comparison_gallery.html')


if __name__ == '__main__':
    main()
