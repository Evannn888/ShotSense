"""Render the M1 rating-tool trial pairs: 5 development photos, decoded original vs current default.

The current default for JPEG is src.lut_natural.process_jpeg (Natural color plus the suggested shadow
lift); its 'adjusted' output is version B. Version A is the same decoded, oriented sRGB original.
Only development photos are used; the sealed acceptance set is not touched.

Usage: python -I make_trial_versions.py <project_root> <work_dir>
"""
import json
import sys
from pathlib import Path

from PIL import Image

root, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(root))
from src.lut_natural import VERSION, process_jpeg  # noqa: E402

sets = json.loads((root / 'artifacts/experiments/m1_photo_sets/m1_sets.json').read_text(encoding='utf-8'))
picks = [sorted((p for p in sets['dev'] if p['bucket'] == bucket), key=lambda p: p['file'])[0]
         for bucket in ('night', 'human', 'indoor', 'backlight_hdr', 'sunset')]
work.mkdir(parents=True, exist_ok=False)
items = []
for pick in picks:
    source = root / 'data/m1_photos' / pick['set_file']
    result, pixels = process_jpeg(source)
    stem = Path(pick['set_file']).stem
    (work / stem).mkdir()
    Image.fromarray(pixels['original']).save(work / stem / 'original.png')
    Image.fromarray(pixels['adjusted']).save(work / stem / 'natural.png')
    (work / stem / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    items.append({'source': pick['set_file'], 'label': pick['bucket'],
                  'A': f'{stem}/original.png', 'B': f'{stem}/natural.png'})
    print(stem, 'shadow strength', result['shadow_adjustment']['strength'], flush=True)
pairs = {'name': 'm1-trial', 'title': '试评：5 张开发照片', 'baseline': 'A', 'candidate': 'B',
         'versions': {'A': '原图（解码后）', 'B': f'现有默认 Natural（{VERSION}）'}, 'items': items}
(work / 'pairs.json').write_text(json.dumps(pairs, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print('rendered', len(items), 'pairs into', work)
