"""Package saved manual-study previews/crops for a local static frontend.

No inference, image re-encoding, production writes, RAW reads or Git operations.
Native PNGs are verified in place and exposed only through a separate allowlist.
"""
from pathlib import Path
from datetime import datetime, timezone
import copy
import hashlib
import json
import shutil

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = HERE / 'dist'
SOURCE = ROOT / 'artifacts/experiments/style_recipe_v3_manual'
PARENT = ROOT / 'artifacts/experiments/style_recipe_v1'
PINS = {
    'freeze.json': '4f89de385698a239714d5cd319bca11b371f64898d4cebdfd853f007b0b86356',
    'run_receipt.json': '4dc2835c3e8d4d10b15b77adab4b5ec18e7e04ce78a522f8e6f3c3d330a6dcab',
    'source_candidates.json': '2ce00e471d17292969f900f9f9e9e7a28213d7b90c6691241c6fc4eec6cf814b',
    'independent_visual_review.json': '906e87e2b1c18233274e9cf0d206e09f947ccad439948c3f3b3ffa39bf3cbe9d',
}
ROUTE_MAP = {
    'original': {'neutral': 'original'},
    'gentle': {'neutral': 'technical_balanced', 'portra': 'balanced_portra400_70',
               'fuji': 'balanced_fuji400h_70', 'teal': 'balanced_teal_70'},
    'strong': {'neutral': 'strong_manual', 'portra': 'strong_portra400_70',
               'fuji': 'strong_fuji400h_70', 'teal': 'strong_teal_70'},
}
ROUTES = [route for modes in ROUTE_MAP.values() for route in modes.values()]
TONE_LABELS = {'original': 'RAW 基础显影', 'gentle': '温和手动明暗', 'strong': '较强手动明暗'}
PALETTES = [
    {'id': 'neutral', 'label': '自然', 'description': '仅选择明暗版本，不叠加配色', 'strength': 0., 'thirdParty': False},
    {'id': 'portra', 'label': 'Portra 暖色', 'description': 'Pat David / Natron 第三方 Portra400 Hald，70%配色',
     'strength': .7, 'thirdParty': True, 'author': 'Pat David', 'license': 'CC BY-SA 4.0', 'officialFilmSimulation': False},
    {'id': 'fuji', 'label': 'Fuji 柔和', 'description': 'Pat David / Natron 第三方 Fuji400H Hald，70%配色',
     'strength': .7, 'thirdParty': True, 'author': 'Pat David', 'license': 'CC BY-SA 4.0', 'officialFilmSimulation': False},
    {'id': 'teal', 'label': '青橙', 'description': '项目现有青橙风格，70%配色',
     'strength': .7, 'thirdParty': False, 'officialFilmSimulation': False},
]
CATEGORY_LABELS = {'portrait_skin': '人像', 'indoor_city': '室内',
                   'landscape_plants': '风景与植物', 'backlight_highcontrast': '逆光与光影'}
NOTES = {
    'raw-a0133': ['手动提亮让幼童的脸、眼睛和手臂更易看清；暖色配色是个人风格选择。',
                  '较强版本也会显露源中颗粒，整体室内暗调会变浅；不是细节恢复。'],
    'raw-a0472': ['手动明暗可改善逆光脸部可读性，配色可再按喜好选择。',
                  '发丝和亮背景仍很强；更亮不代表高光恢复或局部补光。'],
    'raw-a1603': ['较强手动版本使笑容和衣服更能辨认，人物仍明显暗于窗外。',
                  '实际原生裁切中粗颗粒和色噪明显；这不是干净的人像修复或降噪。'],
    'raw-a3663': ['原片的人物已经可读，窗和墙本来就很亮。',
                  '较强版本会使画面和粉色肤色更浅，未必比原片或温和版更好。'],
    'raw-a3746': ['提亮会让烛光中的脸和肩部更易看见。',
                  '皮肤的橙色与颗粒更显，暗背景和烛光气氛变浅；应由用户主动选择。'],
    'raw-a0072': ['较强手动版本明显提高窗框、地板、地毯和家具的可读性。',
                  '源中颗粒仍在，明窗也仍很亮；未进行降噪或窗外高光重建。'],
    'raw-a2009': ['较强版本会使酒店室内更亮，但很强的暖黄光仍然存在。',
                  '现成配色和提亮没有解决中性色问题，不能把亮度改变当作白平衡已修好。'],
    'raw-a1305': ['手动提亮可得到更明亮的旅行记录感。',
                  '较强版本会削弱云、天空和河水的浓淡层次，偏好取决于想保留的气氛。'],
    'raw-a1788': ['原片的玫瑰本来就鲜亮、可读。',
                  '较强版本使花瓣和背景更亮、更浅，不应默认认为更亮就是更好。'],
    'raw-a1417': ['较强版本可呈现更多窗边主体与家具轮廓。',
                  '夕阳眩光和暖雾感也更铺开，剪影层次会变浅；并非局部主体重照明。'],
    'raw-a2754': ['较强版本让狗背部和门边暗处稍易看见。',
                  '亮地板也更抢眼，狗脸仍很暗；整体提亮未解决局部阴影问题。'],
    'raw-a4485': ['较强版本能显示更多上衣、自行车和路面。',
                  '脸仍然暗，落日剪影和金黄天空的对比减弱；保留夕照气氛可能更适合原片。'],
}
LICENSE_FILES = [
    ('licenses/LicenseAdobe.txt', 'LicenseAdobe.txt'),
    ('licenses/LicenseAdobeMIT.txt', 'LicenseAdobeMIT.txt'),
    ('assets/UPSTREAM_README.md', 'Natron-UPSTREAM-README.md'),
    ('assets/PROVENANCE.md', 'Natron-PROVENANCE.md'),
    ('assets/manifest.json', 'Natron-asset-manifest.json'),
]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def read(path):
    return json.loads(Path(path).read_text())


def relative(path):
    return str(Path(path).relative_to(ROOT))


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp-data-build')
    temporary.write_bytes(data)
    temporary.replace(path)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))


def copy_exact(source, target, expected=None):
    digest = sha(source)
    if expected is not None and digest != expected:
        raise RuntimeError('Saved input differs from its recorded hash: ' + relative(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.tmp-data-build')
    shutil.copy2(source, temporary)
    if sha(temporary) != digest:
        raise RuntimeError('Byte-exact copy failed')
    temporary.replace(target)
    return {'source': relative(source), 'path': relative(target),
            'sha256': digest, 'bytes': target.stat().st_size, 'byteExactCopy': True}


def source_document(cases):
    lines = ['# Saved manual-study samples: sources and limitations', '',
             'This local frontend displays previously saved previews and true512-pixel native crops. '
             'It does not infer a new result, edit uploads, or select an automatically preferred style. '
             '“Original” is the fixed camera-WB RAW basic development. Gentle/strong are explicit manual versions, '
             'and palette blends are fixed70%. Source labels, notes and camera information are display metadata only.', '',
             'All12images are reused TRAIN development examples from MIT-Adobe FiveK. '
             'They are not new held-out photos or an independent human preference study. '
             'Read the unchanged [Adobe](LicenseAdobe.txt) and [Adobe+MIT](LicenseAdobeMIT.txt) research-license notices. '
             'The per-file choice between those two notices was not established locally; both are retained. '
             'Do not infer a commercial-use grant or verified photographer identity from DNG metadata.', '',
             'The Portra400/Fuji400H Hald looks are credited to Pat David in the pinned Natron collection '
             '`af7b50d4caf6244fb6895a647f5b6a84efe7931a`, which declares CC BY-SA4.0. '
             'Film names are third-party approximations, not film-company certification or endorsement. '
             'The project Teal style is a separate current deterministic look.', '',
             '- [Unchanged Natron attribution/license/trademark declaration](Natron-UPSTREAM-README.md)',
             '- [Existing collection provenance](Natron-PROVENANCE.md)',
             '- [Pinned asset manifest](Natron-asset-manifest.json)', '',
             'Only previews/crops are copied here. Native PNGs remain in place and may be downloaded only through '
             'the separately checked local allowlist. No external image/script requests are required.', '',
             '## Source-photo metadata', '']
    for case in cases:
        source = case['source']
        lines += ['### ' + case['id'] + ' — ' + case['title'], '',
                  '- DNG: `' + source['rawFilename'] + '`',
                  '- Metadata credit: ' + source['artistMetadata'],
                  '- Camera: ' + case['camera'],
                  f"- Fixed native development: {case['width']}×{case['height']} pixels; all variants retain this geometry.",
                  '- Source page: ' + source['pageUrl'], '- Recorded source URL: ' + source['url'],
                  '- Development observation: ' + ' '.join(case['notes']), '']
    lines += ['## Rebuild', '', 'From the project root, with the frozen historical outputs present:', '',
              '```sh', 'venv/bin/python frontend/build_data.py', '```', '',
              'The builder verifies the pinned manual-study receipt/freeze/source manifest, exact per-photo record identity, '
              'all108native PNG hashes and dimensions, inherited frozen control hashes, saved strong preview/crop hashes, '
              'and every copied file. No native PNGs are copied into this static directory. '
              'The separate frontend/data_manifest.json records all source/copy bindings and the builder hash.', '']
    return '\n'.join(lines)


def main():
    for name, digest in PINS.items():
        if sha(SOURCE / name) != digest:
            raise RuntimeError('Pinned historical metadata changed: ' + name)
    frozen = read(SOURCE / 'freeze.json')
    receipt = read(SOURCE / 'run_receipt.json')
    source_doc = read(SOURCE / 'source_candidates.json')
    reviews = read(SOURCE / 'independent_visual_review.json')
    if len(ROUTES) != 9 or len(set(ROUTES)) != 9 or ROUTE_MAP['original'] != {'neutral': 'original'}:
        raise RuntimeError('Exactly nine real variants; original has no palette variants')
    rows = {row['id']: row for row in source_doc['photos']}
    review_ids = {row['id'] for row in reviews['photos']}
    if len(receipt['photos']) != 12 or set(rows) != set(NOTES) or set(rows) != review_ids:
        raise RuntimeError('Exactly12approved reviewed source rows required')
    records, cases, copied, native_entries, native_bindings = [], [], [], {}, []
    receipt_by_id = {row['id']: row for row in receipt['photos']}
    for source_row in source_doc['photos']:
        pid = source_row['id']
        record_path = SOURCE / 'results' / pid / 'record.json'
        record = read(record_path)
        if canonical(record) != canonical(receipt_by_id[pid]):
            raise RuntimeError('Source record differs from pinned receipt: ' + pid)
        if source_row['split'] != 'train' or source_row['source_kind'] != 'raw_baseline':
            raise RuntimeError('Only selected TRAIN RAW-baseline rows allowed')
        if record['size'] != source_row['actual_dimensions_px'] or record['source_sha256'] != source_row['sha256']:
            raise RuntimeError('Baseline source dimensions/hash mismatch')
        parent_record_path = PARENT / 'results' / pid / 'record.json'
        parent_record_hash = sha(parent_record_path)
        expected_parent_hash = frozen['files'].get(relative(parent_record_path))
        if parent_record_hash != expected_parent_hash:
            raise RuntimeError('Inherited record differs from frozen parent')
        parent_record = read(parent_record_path)
        records.append({'id': pid, 'path': relative(record_path), 'sha256': sha(record_path),
                        'parentRecord': relative(parent_record_path), 'parentRecordSha256': parent_record_hash})
        by_route = {item['route']: item for item in record['outputs']}
        parent_by_route = {item['route']: item for item in parent_record['outputs']}
        variants = {}
        native_entries[pid] = {}
        for stage, palette_routes in ROUTE_MAP.items():
            for palette, route in palette_routes.items():
                item = by_route[route]
                native = SOURCE / item['native_path']
                preview = SOURCE / item['preview_path']
                crop = SOURCE / item['crop_path']
                for path, extension in ((native, '.png'), (preview, '.preview.jpg'), (crop, '.crop.png')):
                    if path != SOURCE / 'results' / pid / (route + extension):
                        raise RuntimeError('Unexpected historical output path')
                native_hash = sha(native)
                if native_hash != item['file_sha256']:
                    raise RuntimeError('Native source hash mismatch: ' + pid + '/' + route)
                with Image.open(native) as image:
                    native_size = list(image.size)
                    if image.format != 'PNG' or image.mode != 'RGB' or image.info.get('srgb') != 0:
                        raise RuntimeError('Native PNG format/sRGB mismatch')
                if native_size != record['size']:
                    raise RuntimeError('Actual native PNG dimensions differ from record/source')
                if item.get('reused_from_prior_trial'):
                    if item['prior_record_sha256'] != parent_record_hash:
                        raise RuntimeError('Inherited route record binding mismatch')
                    parent_item = parent_by_route[route]
                    expected_preview = frozen['files'][relative(PARENT / parent_item['preview_path'])]
                    expected_crop = frozen['files'][relative(PARENT / parent_item['crop_path'])]
                    if frozen['files'][relative(PARENT / parent_item['native_path'])] != native_hash:
                        raise RuntimeError('Inherited native differs from frozen control')
                else:
                    expected_preview = item['preview_file_sha256']
                    expected_crop = item['crop_file_sha256']
                assets_root = DIST / 'assets' / pid
                preview_copy = copy_exact(preview, assets_root / (route + '.preview.jpg'), expected_preview)
                crop_copy = copy_exact(crop, assets_root / (route + '.crop.png'), expected_crop)
                copied.extend([{**preview_copy, 'id': pid, 'route': route, 'kind': 'preview'},
                               {**crop_copy, 'id': pid, 'route': route, 'kind': 'native512_crop'}])
                with Image.open(preview) as image:
                    preview_size = list(image.size)
                    if image.mode != 'RGB' or image.format != 'JPEG' or max(image.size) > 1280:
                        raise RuntimeError('Saved preview format/size mismatch')
                with Image.open(crop) as image:
                    crop_size = list(image.size)
                    if image.format != 'PNG' or image.mode != 'RGB' or crop_size != [512, 512]:
                        raise RuntimeError('Saved native crop format/size mismatch')
                palette_label = next(item['label'] for item in PALETTES if item['id'] == palette)
                label = TONE_LABELS[stage] + (' + ' + palette_label + ' 70%' if palette != 'neutral' else '')
                variants[route] = {'preview': str((assets_root / preview.name).relative_to(DIST)),
                    'crop': str((assets_root / crop.name).relative_to(DIST)),
                    'previewWidth': preview_size[0], 'previewHeight': preview_size[1],
                    'cropWidth': crop_size[0], 'cropHeight': crop_size[1],
                    'nativeWidth': native_size[0], 'nativeHeight': native_size[1],
                    'fileSha256': native_hash, 'pixelSha256': item['pixel_sha256'],
                    'previewSha256': preview_copy['sha256'], 'cropSha256': crop_copy['sha256'],
                    'routeLabel': label, 'stage': stage, 'palette': palette, 'nativeKey': pid + '/' + route}
                native_entries[pid][route] = {'path': relative(native), 'sha256': native_hash,
                    'pixelSha256': item['pixel_sha256'], 'width': native_size[0], 'height': native_size[1],
                    'downloadName': 'shotsense-' + pid + '-' + route + '.png', 'mime': 'image/png'}
                native_bindings.append({'id': pid, 'route': route, **native_entries[pid][route],
                                        'record': relative(record_path), 'recordSha256': sha(record_path)})
        camera_metadata = copy.deepcopy(source_row.get('camera') or {})
        camera = ' '.join(str(camera_metadata.get(key) or '').strip() for key in ('make', 'model')).strip()
        # Avoid duplicating maker when model already contains it.
        make, model = str(camera_metadata.get('make') or ''), str(camera_metadata.get('model') or '')
        if make and model.lower().startswith(make.lower()):
            camera = model
        artist = str(source_row.get('artist') or 'unknown')
        identified = artist.lower() != 'unknown' and not artist.startswith('Individual source photographer not identified')
        credit = 'MIT-Adobe FiveK · ' + (artist + '（DNG元数据）' if identified else '摄影者未在本地元数据中确认')
        left, top, right, bottom = record['roi_box']
        cases.append({'id': pid, 'title': source_row.get('subject_zh') or pid,
            'category': source_row['category'], 'categoryLabel': CATEGORY_LABELS[source_row['category']],
            'width': record['size'][0], 'height': record['size'][1], 'sourceId': source_row['source_id'],
            'camera': camera or '相机型号未知', 'cameraMetadata': camera_metadata, 'credit': credit,
            'notes': NOTES[pid], 'notesAreDisplayOnly': True, 'manualOnly': True,
            'notesSource': {'path': relative(SOURCE / 'independent_visual_review.json'),
                            'sha256': PINS['independent_visual_review.json'], 'sourceId': pid,
                            'type': 'simplified existing assistant development observations; not human preference'},
            'roi': {'x': left, 'y': top, 'width': right - left, 'height': bottom - top,
                    'box': record['roi_box'], 'reason': record['roi_reason']},
            'source': {'dataset': 'MIT-Adobe FiveK', 'rawFilename': source_row['raw_filename'],
                'url': source_row['source_url'], 'pageUrl': source_row['page_url'],
                'artistMetadata': artist, 'license': source_row['license'],
                'licenseUrl': source_row['license_url'], 'licenseDocuments': ['licenses/LicenseAdobe.txt', 'licenses/LicenseAdobeMIT.txt']},
            'variants': variants})
        print('PACKAGED', pid, len(variants), 'saved variants', flush=True)
    licenses = []
    for source, name in LICENSE_FILES:
        licenses.append(copy_exact(SOURCE / source, DIST / 'licenses' / name))
    atomic_bytes(DIST / 'licenses/SOURCES.md', source_document(cases).encode('utf-8'))
    licenses.append({'source': 'generated display-only source/attribution note',
                     'path': relative(DIST / 'licenses/SOURCES.md'), 'sha256': sha(DIST / 'licenses/SOURCES.md'),
                     'bytes': (DIST / 'licenses/SOURCES.md').stat().st_size, 'byteExactCopy': False})
    data = {'schemaVersion': 1, 'title': 'ShotSense · 真实样本对照',
        'description': '保存的 RAW 基础显影、手动明暗与配色研究样本。展示选择不是自动修图默认。',
        'automaticSelection': False, 'displayMetadataOnly': True,
        'defaults': {'caseId': 'raw-a0472', 'tone': 'gentle', 'palette': 'portra'},
        'defaultCaseId': 'raw-a0472', 'defaultToneMode': 'gentle', 'defaultPalette': 'portra',
        'toneModes': ['original', 'gentle', 'strong'], 'toneModeLabels': TONE_LABELS,
        'routeMap': ROUTE_MAP, 'palettes': PALETTES,
        'categories': [{'id': key, 'label': value, 'count': sum(case['category'] == key for case in cases)}
                       for key, value in CATEGORY_LABELS.items()],
        'cases': cases, 'source': {'dataset': 'MIT-Adobe FiveK', 'scope': '12 reused TRAIN development RAW sources',
            'nativeCount': len(native_bindings), 'licenses': ['licenses/LicenseAdobe.txt', 'licenses/LicenseAdobeMIT.txt'],
            'paletteAttribution': 'Pat David / Natron, CC BY-SA4.0, third-party approximations; no film-company certification'},
        'docLinks': [{'label': '来源、许可与实验边界', 'href': 'licenses/SOURCES.md'},
                     {'label': 'Adobe 研究许可', 'href': 'licenses/LicenseAdobe.txt'},
                     {'label': 'Adobe + MIT 研究许可', 'href': 'licenses/LicenseAdobeMIT.txt'},
                     {'label': '第三方配色署名与许可', 'href': 'licenses/Natron-UPSTREAM-README.md'}]}
    native_map = {'schemaVersion': 1, 'pathBase': 'project-root', 'readOnly': True,
                  'source': relative(SOURCE), 'nativeCount': len(native_bindings), 'entries': native_entries}
    write_json(DIST / 'data.json', data)
    write_json(HERE / 'native-map.json', native_map)
    after = {name: sha(SOURCE / name) for name in PINS}
    if after != PINS:
        raise RuntimeError('Historical metadata changed while packaging')
    if len(cases) != 12 or len(native_bindings) != 108 or len(copied) != 216:
        raise RuntimeError('Unexpected package counts')
    manifest = {'schemaVersion': 1, 'createdUtc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'byte-exact copy of saved previews/native512 crops for local frontend; no image processing/inference',
        'builder': {'path': relative(Path(__file__)), 'sha256': sha(Path(__file__))},
        'sourceMetadata': [{'path': relative(SOURCE / name), 'sha256': digest} for name, digest in PINS.items()],
        'sourceRecords': records, 'nativeAllowlistBindings': native_bindings,
        'copiedImages': copied, 'licenseAndSourceDocuments': licenses,
        'outputs': {'data': {'path': relative(DIST / 'data.json'), 'sha256': sha(DIST / 'data.json'), 'bytes': (DIST / 'data.json').stat().st_size},
                    'nativeMap': {'path': relative(HERE / 'native-map.json'), 'sha256': sha(HERE / 'native-map.json'), 'bytes': (HERE / 'native-map.json').stat().st_size}},
        'caseCount': len(cases), 'variantsPerCase': 9, 'copiedImageCount': len(copied),
        'previewCount': 108, 'nativeCropCount': 108, 'nativePngCopiedCount': 0,
        'nativePngHashesAndDimensionsVerifiedCount': len(native_bindings),
        'copiedImageBytes': sum(item['bytes'] for item in copied),
        'licenseAndSourceDocumentBytes': sum(item['bytes'] for item in licenses),
        'historicalMetadataBefore': PINS, 'historicalMetadataAfter': after,
        'historicalMetadataUnchanged': True, 'inferencePerformed': False, 'reencodingPerformed': False,
        'notesUsedForAlgorithmInput': False}
    write_json(HERE / 'data_manifest.json', manifest)
    print('COMPLETE', len(cases), 'cases;', len(native_bindings), 'native bindings;', len(copied),
          'byte-exact image copies;', manifest['copiedImageBytes'], 'image bytes;',
          manifest['outputs']['data']['bytes'], 'data.json bytes', flush=True)


if __name__ == '__main__':
    main()
