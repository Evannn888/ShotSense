import copy
import json

import numpy as np
import pytest

from src.film_style import (PRESETS, VERSION, _linear_rgb_to_oklab, _srgb_to_linear,
                            analyze_style, compose)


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
    with pytest.raises(ValueError, match='prior film-style render'):
        analyze_style(source, 'warm_film', technical_base=technical,
                      technical_version='film-style-v0')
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
        assert metadata['endpoint_protection']['capped_chromatic_255_values'] == metadata['endpoint_protection']['attempted_chromatic_255_values']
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


def test_mid_chroma_palette_directions_match_look_intent_and_skin_stays_bounded():
    # Moderate-chroma colors found in ordinary photos, not saturated primaries.
    # OKLab's hue angle increases from blue toward violet; cyanward moves lower it.
    patches = np.array([[[90, 115, 145], [70, 150, 170], [110, 150, 110],
                         [80, 170, 105], [190, 125, 95], [170, 120, 90],
                         [255, 255, 255]]], dtype=np.uint8)

    def lab_hue(rgb):
        pixels = rgb.astype(np.float32) / 255.0
        _, a, b = _linear_rgb_to_oklab(_srgb_to_linear(pixels))
        return np.degrees(np.arctan2(b, a))[0] % 360.0

    original_hue = lab_hue(patches)
    outputs = {}
    for preset in PRESETS:
        metadata, outputs[preset] = compose(patches, analyze_style(patches, preset), style_strength=1)
        assert metadata['source_color_profile']['near_monochrome'] is False
    clean_hue = lab_hue(outputs['clean_film'])
    teal_hue = lab_hue(outputs['teal_orange'])
    warm_hue = lab_hue(outputs['warm_film'])
    for pixel in (0, 1):  # blue and cyan move toward cyan (decreasing OKLab hue)
        assert ((clean_hue[pixel] - original_hue[pixel] + 180) % 360 - 180) < -1.0
        assert ((teal_hue[pixel] - original_hue[pixel] + 180) % 360 - 180) < -1.0
    for pixel in (2, 3):  # fresh greens move toward cyan; warm green toward olive
        assert ((clean_hue[pixel] - original_hue[pixel] + 180) % 360 - 180) > 1.0
        assert ((teal_hue[pixel] - original_hue[pixel] + 180) % 360 - 180) > 1.0
        assert ((warm_hue[pixel] - original_hue[pixel] + 180) % 360 - 180) < -1.0
    for output in outputs.values():
        assert output[0, 0].tolist() != patches[0, 0].tolist()
        assert output[0, 1].tolist() != patches[0, 1].tolist()
        assert np.array_equal(output[0, 6], patches[0, 6])
        input_skin = lab_hue(patches[0:1, 4:6])
        output_skin = lab_hue(output[0:1, 4:6])
        skin_delta = (output_skin - input_skin + 180) % 360 - 180
        assert np.max(np.abs(skin_delta)) <= 2.0


def test_plan_rejects_tampered_preset_curve_and_malformed_endpoint():
    source = _source(20, 21)
    plan = analyze_style(source, 'warm_film')
    altered_curve = copy.deepcopy(plan)
    altered_curve['curve']['y'][4] += .001
    with pytest.raises(ValueError, match='curve does not match'):
        compose(source, altered_curve, style_strength=1)

    technical = source.copy()
    bound = analyze_style(source, 'warm_film', technical_base=technical,
                          technical_version='technical-v1')
    malformed = copy.deepcopy(bound)
    malformed['technical_base'] = ['not', 'an', 'identity']
    with pytest.raises(ValueError, match='Malformed technical endpoint'):
        compose(source, malformed, technical_base=technical,
                technical_version='technical-v1', technical_strength=1)


@pytest.mark.parametrize('preset', PRESETS)
def test_primary_complementary_channel_ramps_have_no_gamut_edge_jump(preset):
    # Sweep every channel through all 256 code values for the six RGB/CMY
    # palette directions against dim backgrounds. In particular, this catches
    # restoration of an original 255 channel after its 254 neighbor was gamut
    # compressed (the blue endpoint exposed that failure).
    bases = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255],
                      [0, 255, 255], [255, 0, 255], [255, 255, 0]], dtype=np.uint8)
    backgrounds = np.array([[0, 0, 0], [4, 8, 12], [12, 16, 20]], dtype=np.uint8)
    ramps = []
    for base in bases:
        for background in backgrounds:
            for channel in range(3):
                base_with_background = np.minimum(
                    base.astype(np.int16) + background.astype(np.int16), 255
                ).astype(np.uint8)
                row = np.broadcast_to(base_with_background, (256, 3)).copy()
                row[:, channel] = np.arange(256, dtype=np.uint8)
                ramps.append(row)
    source = np.stack(ramps, axis=0)
    _, result = compose(source, analyze_style(source, preset), style_strength=1)
    adjacent_delta = np.abs(np.diff(result.astype(np.int16), axis=1)).max(axis=2)
    assert int(adjacent_delta.max()) <= 3
    new_full = (result == 255) & (source != 255)
    gray_white = np.all(source == 255, axis=2)[..., None]
    assert not np.any(new_full & ~gray_white)
    new_black_pixels = np.all(result[:, 0] == 0, axis=1) & ~np.all(source[:, 0] == 0, axis=1)
    assert not np.any(new_black_pixels)
