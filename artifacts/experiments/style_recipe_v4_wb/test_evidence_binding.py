"""Actual TRAIN-source/cross-source fail-closed tests; never run WB or scene inference."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE)]
import copy
from datetime import datetime, timezone
import hashlib
import json
import onnxruntime as ort
from src.photo_input import decode_photo
from evidence_binding import IDS, SCENE, context, canonical, sha, validate_bound_evidence


def run():
    calls = []
    original_session = ort.InferenceSession
    def forbidden_session(*args, **kwargs):
        calls.append(True)
        raise AssertionError('Model sessions forbidden in pre-freeze evidence validation')
    ort.InferenceSession = forbidden_session
    results = []
    def check(name, function, reject=False):
        try:
            function()
            passed, detail = not reject, 'accepted' if not reject else 'UNSAFE acceptance'
        except (ValueError, KeyError, TypeError) as error:
            passed, detail = reject, type(error).__name__ + ': ' + str(error)
        results.append({'name': name, 'pass': passed, 'expected': 'reject' if reject else 'accept', 'detail': detail})
    try:
        trusted = context()  # proves all13 TRAIN memberships before reading pixels
        loaded = {}
        for identity in IDS:
            row = trusted['source_rows'][identity]
            rgb, _ = decode_photo(ROOT / row['path'])
            raw = (SCENE / 'results' / identity / 'scene_evidence.json').read_bytes()
            record = json.loads((SCENE / 'results' / identity / 'record.json').read_text())
            loaded[identity] = (row, rgb, raw, record)
            def positive(row=row, rgb=rgb, raw=raw, record=record):
                actual, proof = validate_bound_evidence(row, rgb, raw, record, trusted, sha(ROOT / row['path']))
                assert actual == json.loads(raw)['evidence'] and proof['source']['size'] == [rgb.shape[1], rgb.shape[0]]
            check('exact_actual_pair_' + identity, positive)
        for left in IDS:
            for right in IDS:
                if left == right:
                    continue
                row, rgb, _, _ = loaded[left]
                _, _, other_bytes, other_record = loaded[right]
                check('cross_source_' + left + '_with_' + right,
                      lambda row=row, rgb=rgb, data=other_bytes, record=other_record:
                      validate_bound_evidence(row, rgb, data, record, trusted, sha(ROOT / row['path'])), True)
        identity = IDS[0]
        row, rgb, raw, record = loaded[identity]
        def actual_case(**changes):
            return validate_bound_evidence(changes.get('row', row), changes.get('rgb', rgb),
                changes.get('raw', raw), changes.get('record', record), changes.get('trusted', trusted),
                changes.get('actual_hash', row['sha256']))
        changed = rgb.copy(); changed[0, 0, 0] ^= 1
        check('changed_one_native_source_code', lambda: actual_case(rgb=changed), True)
        check('changed_native_geometry', lambda: actual_case(rgb=rgb[:-1]), True)
        check('non_uint8_source', lambda: actual_case(rgb=rgb.astype('float32')), True)
        check('wrong_actual_source_file_sha', lambda: actual_case(actual_hash='0' * 64), True)
        check('damaged_cached_evidence_bytes', lambda: actual_case(raw=raw + b' '), True)
        bad_record = copy.deepcopy(record); bad_record['source_sha256'] = '0' * 64
        check('prior_record_tamper', lambda: actual_case(record=bad_record), True)
        # Exercise structural checks even after an artificial in-memory re-sign.
        # The real loader additionally pins the untouched outer receipt bytes.
        def malformed(name, mutate):
            wrapper = json.loads(raw)
            mutate(wrapper)
            wrapper['cache_key'] = hashlib.sha256(canonical(wrapper['cache_key_payload']).encode()).hexdigest()
            data = json.dumps(wrapper, allow_nan=True).encode()
            rec = copy.deepcopy(record)
            rec['scene_evidence_sha256'] = hashlib.sha256(data).hexdigest()
            rec['scene_evidence_cache_key'] = wrapper['cache_key']
            ctx = copy.deepcopy(trusted); ctx['receipt_records'][identity] = rec
            check(name, lambda: actual_case(raw=data, record=rec, trusted=ctx), True)
        malformed('re_signed_wrong_source_binding', lambda w: w['source'].__setitem__('decoded_pixel_sha256', '0' * 64))
        malformed('wrong_parent_freeze', lambda w: w.__setitem__('freeze_sha256', '0' * 64))
        malformed('wrong_model_in_result', lambda w: w['evidence'].__setitem__('model_sha256', '0' * 64))
        malformed('wrong_text_in_result', lambda w: w['evidence'].__setitem__('text_sha256', '0' * 64))
        malformed('missing_actual_evidence_result_key', lambda w: w.__setitem__('result', w.pop('evidence')))
        malformed('missing_second_view', lambda w: w['evidence']['views'].pop('center_crop'))
        malformed('missing_subject_label', lambda w: w['evidence']['views']['full_frame']['subject'].pop('people'))
        malformed('missing_lighting_label', lambda w: w['evidence']['views']['full_frame']['lighting'].pop('night'))
        for label, value in [('bool', True), ('nan', float('nan')), ('infinity', float('inf')), ('outside_cosine', 1.001)]:
            malformed('illegal_score_' + label,
                      lambda w, value=value: w['evidence']['views']['full_frame']['lighting'].__setitem__('night', value))
        malformed('unavailable_cache_cannot_silently_become_none', lambda w: w['evidence'].__setitem__('status', 'unavailable'))
        def change_recognizer(w, key, value):
            w['recognizer'][key] = value
            w['cache_key_payload']['recognizer'][key] = copy.deepcopy(value)
        for key in ('model_sha256', 'text_sha256', 'scene_code_sha256', 'decoder_code_sha256'):
            malformed('re_signed_wrong_recognizer_' + key, lambda w, key=key: change_recognizer(w, key, '0' * 64))
        wrong_runtime = copy.deepcopy(json.loads(raw)['recognizer']['runtime']); wrong_runtime['provider'] = 'wrong_provider'
        malformed('re_signed_wrong_runtime', lambda w: change_recognizer(w, 'runtime', wrong_runtime))
        assert not calls, 'No model session may be constructed'
    finally:
        ort.InferenceSession = original_session
    payload = {'status': 'passed' if all(r['pass'] for r in results) else 'failed',
               'created_utc': datetime.now(timezone.utc).isoformat(), 'check_count': len(results),
               'cross_source_rejections': sum(r['pass'] and r['name'].startswith('cross_source_') for r in results),
               'wb_inference_performed': False, 'scene_inference_performed': False,
               'model_session_construction_calls': len(calls), 'tests': results,
               'training_validation': context()['training'],
               'test_code_sha256': sha(Path(__file__)), 'adapter_sha256': sha(HERE / 'evidence_binding.py')}
    path = HERE / 'evidence_validation_tests.json'
    if path.exists():
        raise RuntimeError('Preserve prior test log; use a new attempt filename')
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(payload['status'], len(results), 'checks;', payload['cross_source_rejections'], 'cross-source rejections; no inference')
    if payload['status'] != 'passed':
        raise AssertionError('Evidence-binding preflight failed; inspect preserved log')


if __name__ == '__main__':
    run()
