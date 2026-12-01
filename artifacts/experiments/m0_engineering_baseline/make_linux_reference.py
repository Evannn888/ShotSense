"""Record what the numeric parity tests should expect on this Linux host (M0, 2026-12-01).

Their frozen references (data/processed caches, the color-v2 candidate.png) were built on macOS. On this host the
same code rounds a few float32 values differently, so tests/linux_reference.json pins the values produced here.
The Mac references stay unchanged and remain the expectation on macOS. Rerun after a Python or library upgrade.

Usage: venv/bin/python -I make_linux_reference.py <project_root>
"""
import hashlib
import io
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
from src.image_io import decode_semantic_image  # noqa: E402
from src.preprocess import extract_inputs  # noqa: E402
from src.semantic_candidate import extract_candidate_inputs, validate_candidate_cache  # noqa: E402
from artifacts.experiments.quality_stage_v2.candidate import correct  # noqa: E402  frozen independent color-v2


def gap(actual, mac):
    diff = np.abs(np.asarray(actual, np.float64) - np.asarray(mac, np.float64))
    return {'differing': int((diff > 0).sum()), 'of': int(diff.size), 'max_abs': float(diff.max()),
            'max_rel': float((diff / np.maximum(np.abs(np.asarray(mac, np.float64)), 1e-30)).max())}


# test_inference (pilot and full caches) and test_letterbox_pipeline all start from the same first cached photo.
ids = []
for cache in ('data/processed/pilot', 'data/processed'):
    with np.load(root / cache / 'metadata.npz') as data:
        ids.append(str(data['ids'][0]))
        mac_physical = data['X'][0]
pilot = root / 'data/processed/model_vnext/letterbox-pilot'
dataset = validate_candidate_cache(pilot)
ids.append(str(dataset.ids[0]))
assert len(set(ids)) == 1, ids
photo = ids[0]
raw = next(p for p in (root / 'data/raw/dngs').iterdir() if p.name.lower() == photo)
physical, _, _ = extract_inputs(raw)
candidate_physical, letterbox_jpeg, _ = extract_candidate_inputs(raw)
assert np.array_equal(candidate_physical, physical) and physical.dtype == np.float32
image, mac_image = decode_semantic_image(io.BytesIO(letterbox_jpeg)), dataset[0][0].numpy()

# test_white_balance: run the UI worker, then the frozen independent correct() on the worker's decode and evidence.
source = root / 'data/user_photo_diagnostics/quality-stage-v2/second/second-indoor-2.jpg'
mac_candidate = np.asarray(Image.open(source.with_suffix('') / 'candidate.png'))
with tempfile.TemporaryDirectory() as folder:
    subprocess.run([sys.executable, '-m', 'src.lut_natural', str(source), '--automatic-color',
                    '--output', folder + '/result.json', '--preview-source', folder + '/pixels.npz'],
                   cwd=root, check=True, capture_output=True, timeout=120)
    evidence = json.loads(Path(folder, 'result.json').read_text())['automatic_color']['scene_analysis']
    with np.load(folder + '/pixels.npz') as cached:
        original, worker = cached['original'], cached['adjusted']
_, independent = correct(original, evidence)
assert np.array_equal(independent, worker), 'UI worker and independent color-v2 disagree on this host'

reference = {
    'recorded': '2026-12-01',
    'host': platform.platform() + ', Python ' + platform.python_version(),
    'note': 'Expected values on this Linux host for tests whose frozen references were built on macOS. '
            'Produced by artifacts/experiments/m0_engineering_baseline/make_linux_reference.py; '
            'the Mac references are unchanged. gap_to_mac records how far this host is from them.',
    'photo': photo,
    'physical': [float(value) for value in physical],
    'letterbox_jpeg_sha256': hashlib.sha256(letterbox_jpeg).hexdigest(),
    'wb_photo': source.name,
    'wb_candidate_rgb_sha256': hashlib.sha256(np.ascontiguousarray(independent)).hexdigest(),
    'gap_to_mac': {'physical': gap(physical, mac_physical), 'letterbox_image': gap(image, mac_image),
                   'wb_candidate': gap(independent, mac_candidate)},
}
assert np.array_equal(np.array(reference['physical'], dtype=np.float32), physical)
out = root / 'tests/linux_reference.json'
out.write_text(json.dumps(reference, indent=2) + '\n', encoding='utf-8')
print(json.dumps(reference['gap_to_mac']), '->', out)
