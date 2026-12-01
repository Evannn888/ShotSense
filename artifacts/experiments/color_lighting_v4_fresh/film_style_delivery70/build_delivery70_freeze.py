"""Create the immutable delivery-70 envelope; this does not read held-out photos."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
FRESH = HERE.parent
V2 = FRESH / 'film_style_v2'
MANIFEST = FRESH / 'acquisition' / 'frozen_manifest.json'
OUT = HERE / 'delivery70_freeze.json'
EXPECTED_MANIFEST = '55e1f952b7dec54928e8132f494ea33ce70b8066ae875d09fa4555c72c5b5272'
EXPECTED_PARENT_FREEZE = 'af26e7672d5d1b70e4c29f535dd78f329559e5cda59450cf5fabf55ccaa9bdc3'
EXPECTED_APP = 'cc7c22f13d0eb5162edffe78b090f2c26cfb89a338eabe444b6790ca1ccecafd'
EXPECTED_UI_TESTS = '82592f6be0c80e88fb415087a3e9a488ff424dc17bdf257fa9e372d265b2cf28'
PRESETS = ('warm_film', 'clean_film', 'teal_orange')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f'Missing {label}: {path}')
    actual = sha(path)
    if actual != expected:
        raise RuntimeError(f'{label} changed: expected {expected}, got {actual}')
    return actual


def main():
    if OUT.exists():
        raise RuntimeError('The delivery-70 freeze is immutable and already exists')
    manifest_hash = require_hash(MANIFEST, EXPECTED_MANIFEST, 'frozen acquisition manifest')
    parent_freeze_path = V2 / 'candidate_freeze.json'
    parent_freeze_hash = require_hash(parent_freeze_path, EXPECTED_PARENT_FREEZE, '100% candidate freeze')
    parent_freeze = json.loads(parent_freeze_path.read_text(encoding='utf-8'))
    if parent_freeze.get('candidate', {}).get('version') != 'film-style-v2':
        raise RuntimeError('Expected the audited film-style-v2 pixel candidate')
    if parent_freeze.get('manifest_sha256') != manifest_hash:
        raise RuntimeError('100% development freeze and acquisition manifest differ')
    if parent_freeze.get('candidate', {}).get('core_sha256') != hashlib.sha256((ROOT / 'src/film_style.py').read_bytes()).hexdigest():
        raise RuntimeError('Film-style pixel core changed since the 100% freeze')

    parent_review_path = V2 / 'PARENT_DEV_REVIEW_100.json'
    parent_review_hash = require_hash(
        parent_review_path,
        '99ef0f8ebfc421abff5da667902402a23dad450e2bbda922471818d2508aff9d',
        'root 100% review receipt',
    )
    parent_review = json.loads(parent_review_path.read_text(encoding='utf-8'))
    if parent_review.get('candidate_freeze_sha256') != parent_freeze_hash:
        raise RuntimeError('100% review is not bound to the existing candidate freeze')
    dose_decision_path = V2 / 'dose70_root_decision.json'
    dose_decision = json.loads(dose_decision_path.read_text(encoding='utf-8'))
    dose_receipt_path = V2 / 'dose70_dev' / 'dose70_validation.json'
    dose_receipt = json.loads(dose_receipt_path.read_text(encoding='utf-8'))
    if (dose_decision.get('approved_default_style_strength') != 0.7
            or dose_decision.get('technical_strength') != 0.0
            or dose_decision.get('preserve_style100_as_optional_strong') is not True
            or dose_decision.get('evidence_sha256') != sha(dose_receipt_path)):
        raise RuntimeError('Root 70% dose decision or evidence binding is invalid')
    if dose_receipt.get('scope') != 'Style-strength calibration on three existing development images plus one cached 50.33MP hotspot tile; no heldout reads; no full style renders rerun.':
        raise RuntimeError('Unexpected 70% calibration scope; keep development evidence claims precise')
    dose_rows = dose_receipt.get('style070_dev_records', [])
    ids = {row.get('id') for row in dose_rows}
    if len(dose_rows) != 9 or len(ids) != 3 or {row.get('preset') for row in dose_rows} != set(PRESETS):
        raise RuntimeError('70% dose calibration must cover the three reviewed photos and all three looks')
    if any(row.get('style_strength') != 0.7 or row.get('technical_strength') != 0.0
           for row in dose_rows):
        raise RuntimeError('Dose-calibration rows are not style 0.7 / technical 0.0')
    if len(dose_decision.get('calibration_photo_ids', [])) != 3 or set(dose_decision['calibration_photo_ids']) != ids:
        raise RuntimeError('Root decision and 70% calibration photo IDs differ')
    for row in dose_rows:
        path = ROOT / row['style070_png_path']
        require_hash(path, row['style070_png_sha256'], f"70% calibration output {row['id']}/{row['preset']}")
    hotspot_path = ROOT / dose_receipt['native50mp_hotspot']['three_panel_png_path']
    require_hash(hotspot_path, dose_receipt['native50mp_hotspot']['three_panel_png_sha256'], '50 MP dose review tile')

    run_receipt_path = V2 / 'remaining_dev_run_receipt.json'
    run_receipt = json.loads(run_receipt_path.read_text(encoding='utf-8'))
    if (run_receipt.get('candidate_freeze_sha256') != parent_freeze_hash
            or run_receipt.get('all_development_count') != 24
            or run_receipt.get('remaining_dev_count') != 18):
        raise RuntimeError('The preserved 100% development-stress receipt is missing or inconsistent')

    app_path = ROOT / 'app/streamlit_app.py'
    ui_tests_path = ROOT / 'tests/test_photo_delivery_stage.py'
    app_hash = require_hash(app_path, EXPECTED_APP, 'application with 70% style default')
    ui_test_hash = require_hash(ui_tests_path, EXPECTED_UI_TESTS, 'UI style default tests')
    app_text = app_path.read_text(encoding='utf-8')
    if "st.slider('Style strength', 0, 100, 70" not in app_text or "st.slider('Technical correction strength', 0, 100, 0" not in app_text:
        raise RuntimeError('The Automatic panel defaults no longer match style70/technical0')
    candidate = copy.deepcopy(parent_freeze['candidate'])
    candidate['delivery_style_strength'] = 0.7
    candidate['delivery_technical_strength'] = 0.0
    candidate['current_default_equivalence_dev_sha256'] = parent_freeze['current_default_equivalence_dev_sha256']
    candidate['parent_100_candidate_freeze_sha256'] = parent_freeze_hash
    frozen_files = {
        'artifacts/experiments/color_lighting_v4_fresh/film_style_delivery70/build_delivery70_freeze.py': HERE / 'build_delivery70_freeze.py',
        'artifacts/experiments/color_lighting_v4_fresh/film_style_delivery70/evaluate_style_holdout_70.py': HERE / 'evaluate_style_holdout_70.py',
        'artifacts/experiments/color_lighting_v4_fresh/film_style_delivery70/prepare_holdout_sources_70.py': HERE / 'prepare_holdout_sources_70.py',
        'artifacts/experiments/color_lighting_v4_fresh/film_style_delivery70/build_delivery70_gallery.py': HERE / 'build_delivery70_gallery.py',
    }
    if any(not path.is_file() for path in frozen_files.values()):
        raise FileNotFoundError('All dedicated delivery70 release scripts must exist before freezing')

    payload = {
        'schema_version': 1,
        'freeze_status': 'final delivery configuration; no held-out access authorized',
        'delivery_version': 'film-style-v2-style70',
        'candidate': candidate,
        'style_strength': 0.7,
        'technical_strength': 0.0,
        'style_presets': list(PRESETS),
        'parent_100_candidate_freeze_sha256': parent_freeze_hash,
        'parent_100_review_receipt_sha256': parent_review_hash,
        'parent_100_all24_run_receipt_sha256': sha(run_receipt_path),
        'root_delivery_decision_sha256': sha(dose_decision_path),
        'dose70_dev_validation_sha256': sha(dose_receipt_path),
        'dose70_dev_scope': '3 representative development photos / 9 native outputs plus one previously reviewed 50.33 MP hotspot tile; not a full 24-photo 70% run',
        'dose70_calibration_photo_ids': sorted(ids),
        'dose70_output_sha256': {f"{row['id']}:{row['preset']}": row['style070_png_sha256'] for row in dose_rows},
        'dose70_hotspot_review_sha256': dose_receipt['native50mp_hotspot']['three_panel_png_sha256'],
        'manifest_sha256': manifest_hash,
        'baseline_source_freeze_sha256': parent_freeze['baseline_source_freeze_sha256'],
        'current_default_equivalence_dev_sha256': parent_freeze['current_default_equivalence_dev_sha256'],
        'app_sha256': app_hash,
        'ui_test_sha256': ui_test_hash,
        'evaluation_protocol_sha256': sha(HERE / 'DELIVERY70_PROTOCOL.md'),
        'frozen_evaluation_files': {relative: sha(path) for relative, path in frozen_files.items()},
        'scope': {'development': '24 photos rendered at style100 as stress/look review; separate 3-photo style70 dose calibration',
                  'heldout': '24 photos planned at style70/technical0 only after separate source-only review and root inference authorization',
                  'heldout_access_authorized': False},
        'runtime': {'python': sys.version, 'platform': platform.platform()},
        'created_unix': time.time(),
    }
    temp = OUT.with_suffix('.json.tmp')
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temp.replace(OUT)
    print(json.dumps({'delivery_freeze': str(OUT.relative_to(ROOT)),
                      'sha256': sha(OUT), 'style_strength': 0.7,
                      'technical_strength': 0.0, 'heldout_access_authorized': False,
                      'development_scope': payload['scope']['development']}, indent=2))


if __name__ == '__main__':
    main()
