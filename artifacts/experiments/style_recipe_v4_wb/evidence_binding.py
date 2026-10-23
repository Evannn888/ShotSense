"""Fail-closed binding of the exact prior scene cache to each native TRAIN source.

No model sessions, WB inference, score alteration, policy changes or image writes.
The actual v2 result key is `evidence`, not `result`.
"""
from functools import lru_cache
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCENE = Path(__file__).resolve().parent.with_name('style_recipe_v2_scene')
IDS = ('raw-a2009', 'raw-a3663', 'raw-a4485', 'raw-a3746',
       'raw-a0903', 'raw-a0104', 'raw-a0133', 'raw-a2375')
SCENE_FREEZE_SHA = '2f5ff851455089781332beba7c4f1bb088c0cc066b5fa8ca06ef05d666952a63'
SCENE_RECEIPT_SHA = '4e8b5d8810237e76a42dc063d864005f6c76872f89f314d53e292916009e11fc'
MODEL_SHA = '3719246574ad6edba0f5c700ed2cea82210d1318f29689355c3db2e165946a90'
TEXT_SHA = '9c08adcf7174338c0d6dcda27d7f8887c7a92c69b11a4048768564f18b40cee7'
SUBJECTS = ('people', 'natural_landscape', 'indoor_room', 'urban_architecture',
            'animal_pet', 'food', 'object_still_life', 'document_graphic')
LIGHTING = ('daylight', 'overcast', 'sunset_sunrise', 'night', 'indoor_artificial',
            'indoor_natural', 'underexposed_daylight')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pixel_sha(rgb):
    return hashlib.sha256(memoryview(np.ascontiguousarray(rgb))).hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def verify_training(document, rows):
    refs = document['split_manifests']
    expected = {'data/processed/splits.json', 'data/processed/model_vnext/splits.json',
                *(str(path.relative_to(ROOT)) for path in
                  (ROOT / 'artifacts/experiments/model_vnext').glob('*/split_manifest.json'))}
    require(len(refs) == 13 and {ref['path'] for ref in refs} == expected, 'all13 split refs required')
    intersection = None
    for ref in refs:
        require(sha(ROOT / ref['path']) == ref['sha256'], 'split hash changed')
        groups = json.loads((ROOT / ref['path']).read_text())['splits']
        train = {str(identity).lower() for identity in groups['train']}
        other = {str(identity).lower() for key, group in groups.items() if key != 'train' for identity in group}
        require(not train.intersection(other), 'train and reserved partitions overlap')
        intersection = train if intersection is None else intersection.intersection(train)
    for row in rows:
        require(row['split'] == 'train' and row['raw_id'].lower() in intersection,
                'source is not TRAIN in every frozen split')
    return {'split_count': len(refs), 'selected_count': len(rows), 'all_selected_train': True,
            'refs': copy.deepcopy(refs)}


@lru_cache(maxsize=1)
def context():
    require(sha(SCENE / 'freeze.json') == SCENE_FREEZE_SHA, 'prior scene freeze changed')
    require(sha(SCENE / 'run_receipt.json') == SCENE_RECEIPT_SHA, 'prior scene receipt changed')
    frozen = json.loads((SCENE / 'freeze.json').read_text())
    receipt = json.loads((SCENE / 'run_receipt.json').read_text())
    document = json.loads((SCENE / 'source_candidates.json').read_text())
    require(sha(SCENE / 'source_candidates.json') == frozen['files'][str((SCENE / 'source_candidates.json').relative_to(ROOT))],
            'prior source manifest changed')
    rows = {row['id']: row for row in document['photos'] if row['id'] in IDS}
    require(set(rows) == set(IDS), 'exact eight prior source rows required')
    training = verify_training(document, list(rows.values()))
    bundle = ROOT / 'data/user_photo_diagnostics/scene-analysis-research-v1'
    for path, expected in ((bundle / 'mobileclip2_s0_image_fp32.onnx', MODEL_SHA),
                           (bundle / 'text_embeddings.npy', TEXT_SHA)):
        require(sha(path) == expected == frozen['files'][str(path.relative_to(ROOT))], 'scene asset changed')
    for name in ('src/scene_policy.py', 'src/photo_input.py'):
        require(sha(ROOT / name) == frozen['files'][name], 'scene/decoder code changed')
    return {'freeze': frozen, 'receipt_records': {row['id']: row for row in receipt['photos']},
            'source_rows': rows, 'document': document, 'training': training}


def validate_bound_evidence(row, rgb, wrapper_bytes, prior_record, trusted,
                            actual_source_file_sha256):
    """Validate actual bytes, exact source and complete score/provenance structure."""
    require(row.get('id') in IDS, 'unapproved source id')
    require(canonical(row) == canonical(trusted['source_rows'][row['id']]), 'source row differs from prior')
    require(canonical(prior_record) == canonical(trusted['receipt_records'][row['id']]), 'prior record differs from pinned receipt')
    require(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3,
            'source must be native uint8 RGB')
    require(actual_source_file_sha256 == row['sha256'], 'actual source file SHA mismatch')
    wrapper = json.loads(wrapper_bytes)
    file_hash = hashlib.sha256(wrapper_bytes).hexdigest()
    require(file_hash == prior_record['scene_evidence_sha256'], 'cached evidence file SHA mismatch')
    source = {'id': row['id'], 'source_id': row['source_id'], 'split': 'train', 'path': row['path'],
              'file_sha256': row['sha256'], 'decoded_pixel_sha256': pixel_sha(rgb),
              'size': [int(rgb.shape[1]), int(rgb.shape[0])],
              'raw_path': row['raw_path'], 'raw_sha256': row['raw_sha256']}
    require(wrapper['source'] == source, 'evidence belongs to another source/file/pixel/size')
    require(prior_record['source_path'] == row['path'] and prior_record['source_sha256'] == row['sha256']
            and prior_record['decoded_pixel_sha256'] == source['decoded_pixel_sha256']
            and prior_record['size'] == source['size'], 'prior record source binding mismatch')
    payload = wrapper['cache_key_payload']
    require(payload['source'] == source and payload['recognizer'] == wrapper['recognizer']
            and payload['freeze_sha256'] == wrapper['freeze_sha256'] == SCENE_FREEZE_SHA,
            'cache payload/top-level lineage mismatch')
    key = hashlib.sha256(canonical(payload).encode()).hexdigest()
    require(key == wrapper['cache_key'] == prior_record['scene_evidence_cache_key'], 'canonical scene cache key mismatch')
    require(prior_record['scene_evidence_path'] == 'results/' + row['id'] + '/scene_evidence.json', 'cache path is not source-specific')
    recognizer = wrapper['recognizer']
    require(recognizer['model'] == 'MobileCLIP2-S0' and recognizer['version'] == 'scene-aware-natural-v2'
            and recognizer['model_sha256'] == MODEL_SHA and recognizer['text_sha256'] == TEXT_SHA,
            'recognizer model/text/version mismatch')
    require(recognizer['scene_code_sha256'] == trusted['freeze']['files']['src/scene_policy.py']
            and recognizer['decoder_code_sha256'] == trusted['freeze']['files']['src/photo_input.py'],
            'recognizer scene/decoder code mismatch')
    require(recognizer['preprocessing'] == trusted['freeze']['preprocessing']
            and recognizer['runtime'] == trusted['freeze']['runtime'], 'recognizer preprocessing/runtime mismatch')
    result = wrapper.get('evidence')
    require(isinstance(result, dict) and result.get('status') == 'available', 'exact available v2 evidence required')
    require(result['model'] == 'MobileCLIP2-S0' and result['model_sha256'] == MODEL_SHA
            and result['text_sha256'] == TEXT_SHA, 'result model/text mismatch')
    require(set(result['views']) == {'full_frame', 'center_crop'}, 'both exact views required')
    for name in ('full_frame', 'center_crop'):
        view = result['views'][name]
        require(set(view) == {'subject', 'lighting'}, 'complete subject/lighting scores required')
        for group, labels in (('subject', SUBJECTS), ('lighting', LIGHTING)):
            require(set(view[group]) == set(labels), 'score labels incomplete')
            for value in view[group].values():
                require(not isinstance(value, bool) and isinstance(value, (int, float))
                        and math.isfinite(value) and -1. <= value <= 1., 'score must be a finite cosine')
    proof = {'status': 'exact_prior_source_bound_evidence_validated', 'source': source,
             'scene_evidence_path': str((SCENE / prior_record['scene_evidence_path']).relative_to(ROOT)),
             'scene_evidence_sha256': file_hash, 'scene_cache_key': key,
             'scene_parent_freeze_sha256': SCENE_FREEZE_SHA, 'scene_parent_receipt_sha256': SCENE_RECEIPT_SHA,
             'actual_result_key': 'evidence', 'recognizer': copy.deepcopy(recognizer),
             'score_structure': 'two views x (8 subjects +7 lighting), finite [-1,1] cosines; no recalibration'}
    return copy.deepcopy(result), proof


def load_bound_evidence(row, rgb):
    trusted = context()
    path = SCENE / 'results' / row['id'] / 'record.json'
    prior_record = json.loads(path.read_text())
    wrapper_path = SCENE / 'results' / row['id'] / 'scene_evidence.json'
    return validate_bound_evidence(row, rgb, wrapper_path.read_bytes(), prior_record,
                                   trusted, sha(ROOT / row['path']))
