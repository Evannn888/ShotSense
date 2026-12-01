"""Parent-supervised frozen development run; never writes to old photos/outputs."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src import automatic_color as repaired
from src import color_lighting_candidate as candidate
from src.photo_delivery import PhotoDelivery
from src.scene_policy import analyze_scene

HERE = Path(__file__).parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def endpoints(a, b):
    return {'new_black': int((np.all(b == 0, -1) & ~np.all(a == 0, -1)).sum()),
            'new_full_positions': int((np.any(b == 255, -1) & ~np.any(a == 255, -1)).sum()),
            'new_full_channels': int(((b == 255) & (a != 255)).sum())}


def main():
    identity = json.loads((HERE / 'frozen_candidate.json').read_text())
    for name, expected in identity['files'].items():
        assert digest(ROOT / name) == expected, name
    output = HERE / 'development'
    output.mkdir(exist_ok=False)
    frozen_path = ROOT / 'artifacts/experiments/quality_stage_v2/automatic_color_v2_frozen.py'
    spec = importlib.util.spec_from_file_location('frozen_automatic_v2', frozen_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    previous = ROOT / 'data/user_photo_diagnostics/practical-stage-v1/evaluation'
    old_outputs = ROOT / 'data/user_photo_diagnostics/quality-stage-v2'
    pairs = [(p.parent.name, p, old_outputs / p.parent.name / 'final.png', p.parent / 'default.png')
             for p in sorted(previous.glob('*/decoded.png'))]
    for batch, name in [('fresh', 'final.png'), ('second', 'candidate.png')]:
        pairs.extend((p.parent.name, p, p.parent / name, p.parent / 'current.png')
                     for p in sorted((old_outputs / batch).glob('*/source.png')))
    assert len(pairs) == 50
    records = []
    for name, path, old_saved_path, default_path in pairs:
        started = time.perf_counter()
        source_hash, old_hash = digest(path), digest(old_saved_path)
        source = np.array(Image.open(path).convert('RGB'))
        evidence = analyze_scene(source)
        _, old_local = old.correct(source, evidence)
        repair_meta, repair_pixels = repaired.correct(source, evidence)
        meta, base, combined = candidate.correct(source, evidence)
        assert meta.get('status') != 'fallback', (name, meta)
        tone_plan = meta['tone_plan']
        _, color_only = candidate.recompose(source, base, tone_plan, 1., 0.)
        _, tone_only = candidate.recompose(source, base, tone_plan, 0., 1.)
        _, zero = candidate.recompose(source, base, tone_plan, 0., 0.)
        assert np.array_equal(zero, source)
        images = {'original': source, 'default': np.array(Image.open(default_path).convert('RGB')),
                  'repaired_color': repair_pixels, 'color_only': color_only,
                  'tone_only': tone_only, 'combined': combined}
        row = {'id': name, 'scope': 'previously inspected development/regression only',
               'source': str(path.relative_to(ROOT)), 'source_sha256': source_hash,
               'saved_old_output_sha256': old_hash, 'size': [source.shape[1], source.shape[0]],
               'repair': repair_meta, 'candidate': meta, 'outputs': {}}
        folder = output / name
        folder.mkdir()
        for label, pixels in images.items():
            data = PhotoDelivery({'original': source, 'adjusted': pixels}).png()
            decoded = np.array(Image.open(io.BytesIO(data)))
            assert np.array_equal(decoded, pixels)
            (folder / (label + '.png')).write_bytes(data)
            ep = endpoints(source, pixels)
            if label not in ('original', 'default'):
                assert ep['new_black'] == ep['new_full_positions'] == 0, (name, label, ep)
            row['outputs'][label] = dict(ep, png_sha256=hashlib.sha256(data).hexdigest(),
                changed_positions=int(np.any(pixels != source, -1).sum()),
                mean_abs_change_codes=float(np.abs(pixels.astype(np.float32)-source).mean()))
        repair_diff = np.any(repair_pixels != old_local, -1)
        pre_black = np.all(old_local == 0, -1) & ~np.all(source == 0, -1)
        # On the same platform, this repair is local to the known newly-black values.
        assert np.all(~repair_diff | pre_black), name
        row['same_platform_repair_changed_positions'] = int(repair_diff.sum())
        row['same_platform_old_new_black'] = int(pre_black.sum())
        row['source_and_old_output_unchanged'] = source_hash == digest(path) and old_hash == digest(old_saved_path)
        assert row['source_and_old_output_unchanged']
        row['seconds'] = time.perf_counter()-started
        records.append(row)
        (folder / 'record.json').write_text(json.dumps(row, indent=2, allow_nan=False)+'\n')
        print(name, 'restored', repair_meta['wb_quantization_restored_pixel_positions'],
              'wb', meta['white_balance'].get('applied'), 'tone', tone_plan['suggestion'], flush=True)
    for group in ('people', 'indoor', 'backlight', 'night', 'sunset', 'landscape', 'fresh', 'second'):
        selected = [r for r in records if r['id'].startswith(group+'-')]
        if not selected:
            continue
        # Each page has at most five photos, with fixed known column labels.
        for page in range((len(selected)+4)//5):
            subset = selected[page*5:page*5+5]
            sheet = Image.new('RGB', (1800, 250*len(subset)), '#eeeeee')
            draw = ImageDraw.Draw(sheet)
            labels = ['original', 'default', 'repaired_color', 'color_only', 'tone_only', 'combined']
            for y, row in enumerate(subset):
                for x, label in enumerate(labels):
                    im = Image.open(output / row['id'] / (label+'.png'))
                    im = ImageOps.contain(im, (294, 220))
                    sheet.paste(im, (300*x+(294-im.width)//2, 250*y+26))
                    draw.text((300*x+4, 250*y+4), row['id']+' '+label, fill='black')
            sheet.save(HERE / f'comparison-{group}-{page+1}.jpg', quality=95, subsampling=0)
    summary = {'scope': '50 reused development/regression photos; no independent preference acceptance',
        'count': len(records), 'repair_restored': sum(r['repair']['wb_quantization_restored_pixel_positions'] for r in records),
        'wb_applied': sum(bool(r['candidate']['white_balance'].get('applied')) for r in records),
        'tone_nonidentity_plans': sum(r['candidate']['tone_plan']['suggestion'] != 'identity' for r in records),
        'all_source_and_old_outputs_unchanged': all(r['source_and_old_output_unchanged'] for r in records),
        'rows': records}
    (HERE / 'development_results.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}), flush=True)


if __name__ == '__main__':
    main()
