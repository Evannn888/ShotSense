"""Documentation-only contain/layout of saved previews; no photo inference.

Run from the project root with venv/bin/python. Historical previews, PNGs, records
and freezes are read-only. Rebuilding verifies the prior manifest's input bytes.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import io
import json
import platform

from PIL import Image, ImageCms, ImageDraw, ImageFont, __version__ as PILLOW_VERSION

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'docs/readme-assets'
EXPERIMENTS = ROOT / 'artifacts/experiments'
FONT = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
BOLD = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
WIDTH = 1600
BACKGROUND = (234, 234, 234)
MAX_BYTES = 500000  # four assets therefore stay below the requested2MB target
SPEC = [
    {'file': 'portrait-tone-style.jpg', 'experiment': 'style_recipe_v3_manual', 'id': 'raw-a0133',
     'title': 'Manual tone and a third-party palette',
     'subtitle': 'Saved research outputs | manual choices, not an automatic/default result',
     'routes': [('original', ['Fixed RAW base']), ('strong_manual', ['Manual tone (strong)']),
                ('strong_portra400_70', ['Manual tone', '+ third-party palette 70%'])],
     'footers': ['MIT-Adobe FiveK a0133 | Photographer not identified in saved DNG metadata',
                 'Portra400 Hald: Pat David / Natron collection; not a Kodak-certified film simulation.']},
    {'file': 'interior-tone.jpg', 'experiment': 'style_recipe_v3_manual', 'id': 'raw-a0072',
     'title': 'Manual tone: a dim interior',
     'subtitle': 'Saved research outputs | same fixed RAW development, stronger manual tone only',
     'routes': [('original', ['Fixed RAW base']), ('strong_manual', ['Manual tone (strong)'])],
     'footers': ['MIT-Adobe FiveK a0072 | Photographer unknown in saved metadata',
                 'Global manual tone; no denoising, local relighting or highlight reconstruction.']},
    {'file': 'backlight-style.jpg', 'experiment': 'style_recipe_v3_manual', 'id': 'raw-a0472',
     'title': 'Backlit portrait: manual tone and palette',
     'subtitle': 'Saved research outputs | explicit manual tone plus a third-party palette at 70%',
     'routes': [('original', ['Fixed RAW base']),
                ('strong_portra400_70', ['Manual tone', '+ third-party palette 70%'])],
     'footers': ['MIT-Adobe FiveK a0472 | DNG metadata credit: Mark Beckelman',
                 'Portra400 Hald: Pat David / Natron collection; not a Kodak-certified film simulation.']},
    {'file': 'wb-mood-cost.jpg', 'experiment': 'style_recipe_v4_wb', 'id': 'raw-a0903',
     'title': 'WB diagnostic: a negative mood tradeoff',
     'subtitle': 'Negative research example | less blue also weakens the cold-fog atmosphere',
     'routes': [('original', ['Fixed RAW base']), ('wb_only', ['WB-only diagnostic', 'Negative mood tradeoff'])],
     'footers': ['MIT-Adobe FiveK a0903 | Photographer not identified in saved DNG metadata',
                 'WB-only saved color endpoint; no tone/style chain. This is not an accepted quality upgrade.']},
]
LICENSE_COPIES = [
    ('artifacts/experiments/style_recipe_v3_manual/licenses/LicenseAdobe.txt', 'licenses/LicenseAdobe.txt'),
    ('artifacts/experiments/style_recipe_v3_manual/licenses/LicenseAdobeMIT.txt', 'licenses/LicenseAdobeMIT.txt'),
    ('artifacts/experiments/style_recipe_v3_manual/assets/UPSTREAM_README.md', 'licenses/lut/UPSTREAM_README.md'),
    ('artifacts/experiments/style_recipe_v3_manual/assets/PROVENANCE.md', 'licenses/lut/PROVENANCE.md'),
    ('artifacts/experiments/style_recipe_v3_manual/assets/manifest.json', 'licenses/lut/manifest.json'),
    ('data/external_models/deep_white_balance/LICENSE.md', 'licenses/DeepWB-LICENSE.md'),
]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def rel(path):
    return str(Path(path).relative_to(ROOT))


def read(path):
    return json.loads(Path(path).read_text())


def atomic_bytes(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp-builder')
    temporary.write_bytes(data)
    temporary.replace(path)


def font(size, bold=False):
    return ImageFont.truetype(str(BOLD if bold else FONT), size)


def centered(draw, text, y, typeface, x0=0, width=WIDTH, fill=(38, 38, 38)):
    bounds = draw.textbbox((0, 0), text, font=typeface)
    text_width = bounds[2] - bounds[0]
    if text_width > width - 12:
        raise ValueError('Label/footer too wide; wrap text without shrinking the photo')
    draw.text((x0 + (width - text_width) // 2, y), text, font=typeface, fill=fill)


def describe_input(spec, route):
    folder = EXPERIMENTS / spec['experiment']
    record_path = folder / 'results' / spec['id'] / 'record.json'
    record = read(record_path)
    item = next(item for item in record['outputs'] if item['route'] == route)
    manifest_path = folder / 'source_candidates.json'
    source = next(row for row in read(manifest_path)['photos'] if row['id'] == spec['id'])
    description = {'source_id': spec['id'], 'raw_source_id': source['source_id'], 'route': route,
                   'experiment': spec['experiment'], 'native_dimensions_px': record['size'],
                   'record_path': rel(record_path), 'record_sha256': sha(record_path),
                   'source_manifest_path': rel(manifest_path), 'source_manifest_sha256': sha(manifest_path),
                   'native_pixel_sha256_from_record': item['pixel_sha256'],
                   'raw_filename': source['raw_filename'], 'raw_path': source['raw_path'],
                   'raw_sha256': source['raw_sha256'], 'source_url': source['source_url'],
                   'source_page_url': source['page_url'], 'source_platform': source['source_platform'],
                   'artist_metadata': source.get('artist'), 'subject_zh': source.get('subject_zh'),
                   'photo_license': source['license'], 'license_evidence': source['license_evidence']}
    for name in ('preview', 'native'):
        path = folder / item[name + '_path']
        with Image.open(path) as image:
            dimensions = list(image.size)
        description[name] = {'path': rel(path), 'sha256': sha(path), 'dimensions_px': dimensions,
                             'bytes': path.stat().st_size}
    if description['native']['sha256'] != item['file_sha256']:
        raise RuntimeError('Historical native differs from the saved record')
    if 'preview_file_sha256' in item and description['preview']['sha256'] != item['preview_file_sha256']:
        raise RuntimeError('Historical preview differs from the saved record')
    if description['native']['dimensions_px'] != record['size']:
        raise RuntimeError('Historical native geometry differs from record')
    return description


def compose(spec, inputs):
    gap, margin = 16, 24
    count = len(inputs)
    cell_width = (WIDTH - 2 * margin - gap * (count - 1)) // count
    previews, profiles, placements = [], [], []
    for item in inputs:
        with Image.open(ROOT / item['preview']['path']) as original:
            if original.mode != 'RGB':
                raise ValueError('Expected already rendered opaque RGB preview')
            icc = original.info.get('icc_profile')
            if not icc or 'srgb' not in ImageCms.getProfileName(ImageCms.ImageCmsProfile(io.BytesIO(icc))).lower():
                raise ValueError('Expected existing sRGB preview; do not silently convert colors')
            profiles.append(icc)
            preview = original.copy()
        original_size = preview.size
        preview.thumbnail((cell_width, 800), Image.Resampling.LANCZOS)
        if preview.width > original_size[0] or preview.height > original_size[1]:
            raise ValueError('Documentation previews must never be upscaled')
        previews.append(preview)
    image_height = max(preview.height for preview in previews)
    image_top = 156
    footer_top = image_top + image_height + 18
    height = footer_top + 70
    canvas = Image.new('RGB', (WIDTH, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    centered(draw, spec['title'], 18, font(28, True))
    centered(draw, spec['subtitle'], 62, font(18))
    for index, (preview, item, (_, labels)) in enumerate(zip(previews, inputs, spec['routes'])):
        x0 = margin + index * (cell_width + gap)
        label_top = 102 if len(labels) == 2 else 114
        for line, label in enumerate(labels):
            centered(draw, label, label_top + line * 25, font(21, True), x0, cell_width)
        draw.rectangle((x0, image_top, x0 + cell_width - 1, image_top + image_height - 1), fill=(220, 220, 220))
        x = x0 + (cell_width - preview.width) // 2
        y = image_top + (image_height - preview.height) // 2
        canvas.paste(preview, (x, y))
        placement = {'route': item['route'], 'label_lines': labels,
                     'paste_box_xywh': [x, y, preview.width, preview.height],
                     'source_preview_dimensions_px': item['preview']['dimensions_px'],
                     'scale_x': preview.width / item['preview']['dimensions_px'][0],
                     'scale_y': preview.height / item['preview']['dimensions_px'][1],
                     'contain_only': True, 'cropped': False, 'upscaled': False}
        placements.append(placement)
    for index, footer in enumerate(spec['footers']):
        centered(draw, footer, footer_top + index * 26, font(17), fill=(65, 65, 65))
    for quality in (90, 88, 86, 84, 82):
        buffer = io.BytesIO()
        canvas.save(buffer, format='JPEG', quality=quality, subsampling=0,
                    progressive=True, optimize=True, icc_profile=profiles[0])
        data = buffer.getvalue()
        if len(data) < MAX_BYTES:
            break
    else:
        raise ValueError('Document JPEG budget exceeded; revise layout before saving')
    path = OUT / spec['file']
    atomic_bytes(path, data)
    with Image.open(path) as check:
        if check.size != canvas.size or check.mode != 'RGB' or check.info.get('icc_profile') != profiles[0]:
            raise RuntimeError('Documentation JPEG dimensions/profile verification failed')
    return {'path': rel(path), 'sha256': sha(path), 'bytes': len(data), 'dimensions_px': list(canvas.size),
            'jpeg_quality': quality, 'jpeg_subsampling': '4:4:4', 'progressive': True,
            'embedded_srgb_icc_sha256': hashlib.sha256(profiles[0]).hexdigest(),
            'placements': placements, 'inputs': inputs, 'title': spec['title'],
            'subtitle': spec['subtitle'], 'footer_lines': spec['footers']}


def sources_text(assets):
    lines = ['# README comparison-image sources', '',
             'These four JPEGs are documentation layouts of **previously saved experiment previews**. '
             'No RAW development, WB/tone/style inference, relighting, denoising, sharpening or new color adjustment was run to create them. '
             'Images were proportionally reduced, placed on a gray background, labelled and JPEG-encoded. They are lossy documentation previews; native PNGs remain local evidence.', '',
             '**Fixed RAW base** means the existing deterministic camera-WB sRGB development, not untouched sensor pixels. '
             'The manual tone/palette examples are offline research choices, not automatic/default application results. '
             'The WB pair is explicitly a negative mood-tradeoff example, not an accepted quality improvement.', '',
             '## Source-photo terms and attribution', '',
             'All four source photographs are MIT-Adobe FiveK research inputs. The preserved terms restrict use to research purposes, '
             'exclude commercial advantage, require the copyright/license to accompany copies, and prohibit endorsement claims. '
             'The local record does not establish which of the two legal file lists applies to each image, so both original notices are retained. '
             'Do not infer a general commercial-use grant or an independently verified photographer identity from DNG metadata.', '',
             '- [Adobe research license](licenses/LicenseAdobe.txt)',
             '- [Adobe + MIT research license](licenses/LicenseAdobeMIT.txt)', '',
             'Source page recorded in the experiment: https://data.csail.mit.edu/graphics/fivek/ . No files were downloaded during this documentation build.', '',
             '## Palette and WB provenance', '',
             'The Portra400-named Hald is credited to **Pat David** in the NatronGitHub/clut collection, pinned to commit '
             '`af7b50d4caf6244fb6895a647f5b6a84efe7931a`. The saved upstream README declares **CC BY-SA 4.0** and retains the trademark/non-endorsement notice. '
             'This is a third-party approximation name, not a Kodak/Fujifilm-certified simulation. The LUT bytes were not changed; the selected saved output used a 70% blend.', '',
             '- [Unmodified upstream license declaration, attribution and trademark text](licenses/lut/UPSTREAM_README.md)',
             '- [Existing acquisition/provenance record](licenses/lut/PROVENANCE.md)',
             '- [Existing pinned collection manifest](licenses/lut/manifest.json)',
             '- [Existing DeepWB model license](licenses/DeepWB-LICENSE.md) (WB-only diagnostic; frozen model/recipe unchanged)', '',
             '## Exact saved inputs', '']
    for asset in assets:
        first = asset['inputs'][0]
        lines += ['### ' + Path(asset['path']).name, '',
                  f"Source: `{first['source_id']}` / `{first['raw_filename']}`. DNG metadata credit: {first['artist_metadata']}.", '',
                  'Original DNG URL recorded in the source manifest: ' + first['source_url'], '',
                  'Columns, left to right:', '']
        for column in asset['inputs']:
            lines += [f"- `{column['route']}` from `{column['experiment']}`; saved preview `{column['preview']['path']}` "
                      f"({column['preview']['dimensions_px'][0]}×{column['preview']['dimensions_px'][1]}), "
                      f"native `{column['native']['path']}` ({column['native']['dimensions_px'][0]}×{column['native']['dimensions_px'][1]})."]
        lines += ['', 'The full source/preview/native/record hashes, dimensions, route labels, placement and output hash are in [manifest.json](manifest.json).', '']
    lines += ['## Rebuild', '',
              'From the repository root, with the historical local experiment inputs still present:', '',
              '```sh', 'venv/bin/python artifacts/experiments/readme_refresh_20261023/build_readme_assets.py', '```', '',
              'The builder verifies recorded native/preview hashes, binds each source record and its original DNG hash, '
              'checks prior documentation input hashes on rebuild, and checks historical freeze bytes before/after. '
              'It never writes historical inputs. Only the four documentation JPEGs, this source note, copied license texts and the document manifest are outputs.', '']
    return '\n'.join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = read(OUT / 'manifest.json') if (OUT / 'manifest.json').exists() else None
    old_inputs = {item['preview']['path']: item for asset in previous['assets'] for item in asset['inputs']} if previous else {}
    frozen_paths = [EXPERIMENTS / name / 'freeze.json' for name in ('style_recipe_v1', 'style_recipe_v3_manual', 'style_recipe_v4_wb')]
    before = {rel(path): sha(path) for path in frozen_paths}
    assets = []
    for spec in SPEC:
        inputs = [describe_input(spec, route) for route, _ in spec['routes']]
        for item in inputs:
            prior = old_inputs.get(item['preview']['path'])
            if prior and any(item[key] != prior[key] for key in ('preview', 'native', 'record_path', 'record_sha256', 'route', 'source_id')):
                raise RuntimeError('Prior documentation input changed; preserve the existing manifest')
        assets.append(compose(spec, inputs))
    copied = []
    for source, destination in LICENSE_COPIES:
        target = OUT / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_bytes(target, (ROOT / source).read_bytes())
        if sha(ROOT / source) != sha(target):
            raise RuntimeError('License/provenance copy mismatch')
        copied.append({'source_path': source, 'path': rel(target), 'sha256': sha(target), 'byte_exact_copy': True})
    after = {rel(path): sha(path) for path in frozen_paths}
    if before != after:
        raise RuntimeError('Historical freeze changed during documentation build')
    total = sum(asset['bytes'] for asset in assets)
    if total >= 2000000:
        raise RuntimeError('Documentation image total must remain below2MB')
    atomic_bytes(OUT / 'SOURCES.md', sources_text(assets).encode('utf-8'))
    manifest = {'version': 'readme-layout-20261023-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'purpose': 'documentation-only layout of saved photographic results; not algorithm rerendering',
                'raw_development_run': False, 'model_inference_run': False, 'color_or_tone_adjustment_run': False,
                'sharpening_run': False, 'crop_or_upscale_run': False,
                'pixel_operations': 'decode existing RGB sRGB preview; LANCZOS downscale-only contain; gray layout/labels; lossy JPEG encoding',
                'image_count': len(assets), 'image_total_bytes': total, 'assets': assets, 'copied_texts': copied,
                'sources_note_sha256': sha(OUT / 'SOURCES.md'),
                'builder': {'path': rel(Path(__file__)), 'sha256': sha(Path(__file__)),
                            'python': platform.python_version(), 'Pillow': PILLOW_VERSION,
                            'font_path': str(FONT), 'font_sha256': sha(FONT),
                            'bold_font_path': str(BOLD), 'bold_font_sha256': sha(BOLD)},
                'historical_freezes_before': before, 'historical_freezes_after': after,
                'historical_freeze_files_unchanged': True,
                'scope': 'selected reused TRAIN research examples; manual positives and WB mood-cost negative; not independent human acceptance or production promotion'}
    atomic_bytes(OUT / 'manifest.json', (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))
    for asset in assets:
        print(asset['path'], asset['dimensions_px'], asset['bytes'], 'bytes', 'quality', asset['jpeg_quality'])
    print('TOTAL', total, 'bytes; historical inputs unchanged; no inference')


if __name__ == '__main__':
    main()
