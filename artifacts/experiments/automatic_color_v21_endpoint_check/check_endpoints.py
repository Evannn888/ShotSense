"""Endpoint regression check for the current automatic-color code (v2.1).

Reruns src.automatic_color.correct in memory on every source used by the
2026-10-14 quality-stage-v2 endpoint verifier (30 development decodes, 12 fresh
and 8 second-batch sources). It records new all-black / new any-channel-255
pixel positions, fallback reasons and timings. It writes no photo outputs, does
not touch the frozen quality-stage-v2 files, and is not a visual or preference
acceptance.
"""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path('/data/Project/ShotSense')
sys.path.insert(0, str(ROOT))
from src.automatic_color import VERSION, _endpoint_counts, correct  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = ROOT / 'data/user_photo_diagnostics'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    items = []
    for path in sorted((DATA / 'practical-stage-v1/evaluation').glob('*/decoded.png')):
        items.append(('development', path.parent.name, path))
    for batch in ('fresh', 'second'):
        for path in sorted((DATA / 'quality-stage-v2' / batch).glob('*/source.png')):
            items.append((batch, path.parent.name, path))
    return items


def main():
    items = sources()
    if len(items) != 50:
        raise SystemExit(f'Expected 50 sources, found {len(items)}')
    rows = []
    for split, name, path in items:
        start = time.perf_counter()
        rgb = np.asarray(Image.open(path).convert('RGB'))
        meta, out = correct(rgb)
        black, full = _endpoint_counts(rgb, out)
        row = {'split': split, 'id': name, 'size': [int(rgb.shape[1]), int(rgb.shape[0])],
               'version': meta.get('version'), 'wb': meta.get('wb'), 'reason': meta.get('reason'),
               'shadow_strength': float(meta.get('shadow_strength', 0.)),
               'new_black_pixel_positions': black, 'new_full_channel_positions': full,
               'mean_abs_change_codes': float(np.abs(out.astype(np.float32) - rgb.astype(np.float32)).mean()),
               'seconds': round(time.perf_counter() - start, 3), 'source_sha256': sha(path)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    failed = [r['id'] for r in rows if r['new_black_pixel_positions'] or r['new_full_channel_positions']]
    fallback = [{'id': r['id'], 'reason': r['reason']} for r in rows if r['reason']]
    summary = {'processing_version': VERSION, 'sources': len(rows),
               'endpoint_pass': len(rows) - len(failed), 'endpoint_failed_ids': failed,
               'new_black_pixel_positions_total': sum(r['new_black_pixel_positions'] for r in rows),
               'new_full_channel_positions_total': sum(r['new_full_channel_positions'] for r in rows),
               'fallback': fallback, 'wb_applied': sum(r['wb'] == 'deepwb_chroma_65pct' for r in rows),
               'verifier_script_sha256': sha(HERE / 'check_endpoints.py'), 'rows': rows,
               'scope': 'In-memory endpoint regression on current code; no outputs written; not visual/preference acceptance.'}
    (HERE / 'results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
