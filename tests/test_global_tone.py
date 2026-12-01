import copy
import json

import numpy as np
import pytest

from src.global_tone import analyze_tone, apply_tone


def explicit_lift_plan(source):
    plan = analyze_tone(source)
    plan['curve'] = {
        'x': [0.0, 0.2, 0.5, 0.78, 1.0],
        'y': [0.0, 0.24, 0.57, 0.82, 1.0],
        'interpolation': 'piecewise-linear',
    }
    return plan


def test_json_round_trip_zero_strength_and_source_immutability():
    source = np.arange(8 * 19 * 3, dtype=np.uint8).reshape(8, 19, 3)
    before = source.copy()
    plan = json.loads(json.dumps(analyze_tone(source), allow_nan=False))
    metadata, result = apply_tone(source, plan, strength=0.0)
    assert np.array_equal(result, source)
    assert np.array_equal(source, before)
    assert metadata['identity'] is True
    assert metadata['source_sha256'] == metadata['output_sha256']


def test_tone_keeps_gray_pixels_neutral_and_ramp_monotone_with_fixed_endpoints():
    ramp = np.linspace(0, 255, 256, dtype=np.uint8)
    source = np.repeat(ramp[:, None, None], 3, axis=2)
    plan = explicit_lift_plan(source)
    metadata, result = apply_tone(source, plan)
    assert np.array_equal(result[:, :, 0], result[:, :, 1])
    assert np.array_equal(result[:, :, 1], result[:, :, 2])
    assert np.all(np.diff(result[:, 0, 0].astype(np.int16)) >= 0)
    assert result[0, 0, 0] == 0
    assert result[-1, 0, 0] == 255
    assert metadata['new_black_pixel_positions'] == 0
    assert metadata['new_full_pixel_positions'] == 0


def test_saturated_colors_are_bounded_without_creating_unintended_full_pixels():
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255],
                       [240, 20, 12], [14, 238, 35], [9, 18, 241]], dtype=np.uint8)
    source = np.tile(colors, (3, 1, 1))
    original = source.copy()
    _, result = apply_tone(source, explicit_lift_plan(source))
    assert np.array_equal(source, original)
    assert not np.any(np.any(result == 255, axis=-1) & ~np.any(source == 255, axis=-1))
    assert np.all((result >= 0) & (result <= 255))
    # Existing full-channel colors remain valid and cannot exceed the uint8 gamut.
    assert np.array_equal(result[:, :3], source[:, :3])


def test_plan_is_source_bound_and_rejects_invalid_version_curve_and_strength():
    source = np.full((5, 7, 3), 90, dtype=np.uint8)
    plan = explicit_lift_plan(source)
    with pytest.raises(ValueError, match='source hash/size'):
        apply_tone(source + np.uint8(1), plan)
    bad = copy.deepcopy(plan)
    bad['version'] = 'future'
    with pytest.raises(ValueError, match='version'):
        apply_tone(source, bad)
    bad = copy.deepcopy(plan)
    bad['curve']['y'] = [0.0, 0.3, 0.29, 0.8, 1.0]
    with pytest.raises(ValueError, match='strictly increasing'):
        apply_tone(source, bad)
    bad = copy.deepcopy(plan)
    bad['curve']['y'][2] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        apply_tone(source, bad)
    for invalid in (-0.01, 1.01, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match='Strength'):
            apply_tone(source, plan, strength=invalid)


def test_automatic_selection_is_conservative_and_emits_json_reasons():
    ordinary = np.full((24, 32, 3), 112, dtype=np.uint8)
    night = np.full((24, 32, 3), 14, dtype=np.uint8)
    very_dark = np.full((24, 32, 3), 10, dtype=np.uint8)
    dim = np.full((24, 32, 3), 32, dtype=np.uint8)
    assert analyze_tone(ordinary)['suggestion'] == 'identity'
    assert analyze_tone(night)['suggestion'] == 'identity'
    assert 'very_dark_source_preserved' in analyze_tone(very_dark)['reasons']
    assert analyze_tone(dim)['suggestion'] != 'identity'
    unavailable = {'status': 'unavailable', 'error': 'recognizer offline'}
    malformed = {'status': 'available', 'views': {'full_frame': {}}}
    assert analyze_tone(dim, evidence=unavailable)['suggestion'] == 'identity'
    assert analyze_tone(dim, evidence=malformed)['suggestion'] == 'identity'
    json.dumps(analyze_tone(dim), allow_nan=False)


def test_scene_policy_views_protect_night_sunset_and_uncertain_light():
    def evidence_for(first, second=None):
        def view(label):
            scores = {name: -0.1 for name in (
                'daylight', 'overcast', 'sunset_sunrise', 'night',
                'indoor_artificial', 'indoor_natural', 'underexposed_daylight')}
            scores[label] = 0.4
            return {'lighting': scores}
        return {'status': 'available', 'views': {
            'full_frame': view(first), 'center_crop': view(second or first)}}

    dim = np.full((24, 32, 3), 32, dtype=np.uint8)
    assert analyze_tone(dim, evidence=evidence_for('daylight'))['suggestion'] != 'identity'
    night = analyze_tone(dim, evidence=evidence_for('night'))
    sunset = analyze_tone(dim, evidence=evidence_for('sunset_sunrise'))
    uncertain = analyze_tone(dim, evidence=evidence_for('daylight', 'overcast'))
    assert 'night_scene_preserved' in night['reasons']
    assert 'sunset_silhouette_preserved' in sunset['reasons']
    assert 'uncertain_lighting_preserved' in uncertain['reasons']
    assert night['suggestion'] == sunset['suggestion'] == uncertain['suggestion'] == 'identity'


def test_identity_curve_at_full_strength_is_reported_as_identity():
    source = np.full((8, 9, 3), 112, dtype=np.uint8)
    plan = analyze_tone(source)
    metadata, result = apply_tone(source, plan, strength=1.0)
    assert np.array_equal(result, source)
    assert metadata['identity'] is True
    assert metadata['identity_reference'] == 'working_base'


def test_endpoint_guard_metadata_reports_post_restore_final_counts():
    source = np.tile(np.array([1, 0, 0], dtype=np.uint8), (4, 5, 1))
    plan = analyze_tone(source)
    plan['curve'] = {
        'x': [0.0, 0.01, 0.2, 0.5, 1.0],
        'y': [0.0, 0.000001, 0.05, 0.3, 1.0],
        'interpolation': 'piecewise-linear',
    }
    metadata, result = apply_tone(source, plan)
    assert np.array_equal(result, source)
    assert metadata['attempted_new_black_pixel_positions'] == source.shape[0] * source.shape[1]
    assert metadata['endpoint_guard_restored_positions'] == source.shape[0] * source.shape[1]
    assert metadata['new_black_pixel_positions'] == 0
    assert metadata['new_full_pixel_positions'] == 0
    assert metadata['identity'] is True


def test_128_row_boundary_is_seamless_and_repeated_application_is_deterministic():
    ramp = np.tile(np.arange(256, dtype=np.uint8), (260, 1))
    source = np.repeat(ramp[..., None], 3, axis=2)
    plan = explicit_lift_plan(source)
    meta_a, result_a = apply_tone(source, plan)
    meta_b, result_b = apply_tone(source, json.loads(json.dumps(plan)))
    assert np.array_equal(result_a, result_b)
    assert meta_a['output_sha256'] == meta_b['output_sha256']
    assert np.array_equal(result_a[126:130], np.repeat(result_a[126:127], 4, axis=0))


def test_working_base_requires_explicit_matching_analysis_source():
    source = np.full((6, 9, 3), 90, dtype=np.uint8)
    plan = explicit_lift_plan(source)
    working = np.full_like(source, 100)
    with pytest.raises(ValueError, match='source hash/size'):
        apply_tone(working, plan)
    meta, result = apply_tone(working, plan, source_rgb=source)
    assert meta['source_sha256'] != meta['working_base_sha256']
    assert np.all(result >= working)
    _, tone_identity = apply_tone(working, plan, strength=0.0, source_rgb=source)
    assert np.array_equal(tone_identity, working)
