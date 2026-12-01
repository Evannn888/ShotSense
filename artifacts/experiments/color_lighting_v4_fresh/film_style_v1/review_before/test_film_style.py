import copy
import json

import numpy as np
import pytest

from src.film_style import PRESETS, VERSION, analyze_style, compose


def _source(height=145, width=53):
    yy, xx = np.mgrid[:height, :width]
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[..., 0] = (20 + xx * 3 + yy) % 244
    rgb[..., 1] = (14 + xx + yy * 2) % 235
    rgb[..., 2] = (32 + xx * 2 + yy) % 250
    return rgb


def test_json_plans_are_source_bound_and_three_explicit_presets_are_distinct():
    source = _source()
    results = []
    for preset in PRESETS:
        plan = json.loads(json.dumps(analyze_style(source, preset), allow_nan=False))
        metadata, output = compose(source, plan, style_strength=1.0)
        assert metadata['version'] == VERSION
        assert metadata['preset'] == preset
        assert output.shape == source.shape and output.dtype == np.uint8
        assert not np.array_equal(output, source)
        results.append(output)
    assert not np.array_equal(results[0], results[1])
    assert not np.array_equal(results[1], results[2])
    assert not np.array_equal(results[0], results[2])

    with pytest.raises(ValueError, match='source hash/size'):
        compose(source + np.uint8(1), analyze_style(source, 'warm_film'), style_strength=1)


def test_zero_strengths_are_exact_identity_and_axes_recompose_from_source():
    source = _source()
    technical = np.clip(source.astype(np.int16) + np.array([4, -3, 2]), 0, 255).astype(np.uint8)
    plan = json.loads(json.dumps(analyze_style(source, 'teal_orange',
                                               technical_base=technical,
                                               technical_version='technical-correction-test-v1')))
    both_zero_meta, both_zero = compose(source, plan, technical_base=technical,
                                        technical_version='technical-correction-test-v1',
                                        technical_strength=0, style_strength=0)
    np.testing.assert_array_equal(both_zero, source)
    assert both_zero_meta['identity'] is True
    tech_only_meta, tech_only = compose(source, plan, technical_base=technical,
                                        technical_version='technical-correction-test-v1',
                                        technical_strength=.5, style_strength=0)
    np.testing.assert_array_equal(tech_only, np.floor(source.astype(np.float32) + .5 *
                                                       (technical.astype(np.float32) - source) + .5).astype(np.uint8))
    assert tech_only_meta['style_strength'] == 0
    styled_meta, styled = compose(source, plan, technical_base=technical,
                                   technical_version='technical-correction-test-v1',
                                   technical_strength=.5, style_strength=.7)
    repeat_meta, repeated = compose(source, plan, technical_base=technical,
                                   technical_version='technical-correction-test-v1',
                                   technical_strength=.5, style_strength=.7)
    np.testing.assert_array_equal(styled, repeated)
    assert styled_meta['output_sha256'] == repeat_meta['output_sha256']
    assert not np.array_equal(styled, tech_only)


def test_optional_technical_endpoint_is_hash_and_version_bound():
    source = _source(8, 11)
    technical = source.copy()
    technical[..., 0] = np.minimum(technical[..., 0].astype(np.uint16) + 2, 255).astype(np.uint8)
    plan = analyze_style(source, 'warm_film', technical_base=technical,
                         technical_version='wb-candidate-v2')
    with pytest.raises(ValueError, match='technical endpoint hash/version/size'):
        compose(source, plan, technical_base=technical, technical_version='wb-candidate-v3',
                technical_strength=1)
    changed = technical.copy()
    changed[0, 0, 0] ^= np.uint8(1)
    with pytest.raises(ValueError, match='technical endpoint hash/version/size'):
        compose(source, plan, technical_base=changed, technical_version='wb-candidate-v2',
                technical_strength=1)
    with pytest.raises(ValueError, match='requires its bound technical endpoint'):
        compose(source, plan)
    with pytest.raises(ValueError, match='technical_version is required'):
        analyze_style(source, 'warm_film', technical_base=technical)
    with pytest.raises(ValueError, match='technical_strength requires'):
        compose(source, analyze_style(source, 'warm_film'), technical_strength=.2)


def test_grayscale_remains_neutral_and_tone_curve_is_monotone():
    ramp = np.linspace(0, 255, 256, dtype=np.uint8)
    source = np.repeat(ramp[:, None, None], 3, axis=2)
    for preset in PRESETS:
        _, result = compose(source, analyze_style(source, preset), style_strength=1)
        assert np.array_equal(result[..., 0], result[..., 1])
        assert np.array_equal(result[..., 1], result[..., 2])
        assert np.all(np.diff(result[:, 0, 0].astype(np.int16)) >= 0)
        assert result[0, 0, 0] == 0 and result[-1, 0, 0] == 255


def test_black_and_new_full_channels_are_source_relative_guarded():
    source = np.tile(np.array([[[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255],
                               [254, 250, 240], [8, 9, 10]]], dtype=np.uint8), (9, 1, 1))
    for preset in PRESETS:
        plan = analyze_style(source, preset)
        metadata, result = compose(source, plan, style_strength=1)
        assert np.array_equal(result[:, 0], source[:, 0])
        assert not np.any((result == 255) & (source != 255))
        assert metadata['endpoint_protection']['restored_new_full_channel_values'] == metadata['endpoint_protection']['attempted_new_full_channel_values']
        assert metadata['endpoint_protection']['restored_new_black_pixels'] == metadata['endpoint_protection']['attempted_new_black_pixels']


def test_explicit_look_is_not_identity_for_a_dark_source_and_strength_validation():
    source = _source(30, 27).astype(np.float32)
    source = np.floor(source * .22).clip(5, 55).astype(np.uint8)
    plan = analyze_style(source, 'warm_film')
    _, result = compose(source, plan, style_strength=1)
    assert not np.array_equal(result, source)
    for invalid in (-.1, 1.1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match='style_strength'):
            compose(source, plan, style_strength=invalid)
    bad_plan = copy.deepcopy(plan)
    bad_plan['version'] = 'film-style-v99'
    with pytest.raises(ValueError, match='version'):
        compose(source, bad_plan)
