"""Numerical/behavior contracts for the isolated base; no photograph tuning."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from technical_base import analyze_technical, apply_technical, VERSION


def dim_color_field(height=193, width=269):
    yy, xx = np.indices((height, width))
    return np.stack((25 + (xx % 28), 20 + (yy % 25), 14 + ((xx + yy) % 24)), axis=-1).astype(np.uint8)


def scene(first, second=None):
    labels = ("daylight", "overcast", "sunset_sunrise", "night",
              "indoor_artificial", "indoor_natural", "underexposed_daylight")
    def view(top):
        return {"lighting": {key: .4 if key == top else -.1 for key in labels}}
    return {"status": "available", "views": {
        "full_frame": view(first), "center_crop": view(second or first)}}


@pytest.mark.parametrize("mode", ["auto", "balanced", "mood"])
def test_json_zero_identity_source_immutability_and_source_binding(mode):
    source = dim_color_field()
    original = source.copy()
    plan = json.loads(json.dumps(analyze_technical(source, mode=mode), allow_nan=False))
    meta, output = apply_technical(source, plan, strength=0)
    assert np.array_equal(source, original)
    assert np.array_equal(output, source)
    assert meta["identity"] and meta["output_sha256"] == meta["source_sha256"]
    other = source.copy()
    other[10, 10, 1] += 1
    with pytest.raises(ValueError, match="source hash/size"):
        apply_technical(other, plan, strength=0)


def test_gray_ramp_monotone_neutral_endpoints_and_bounded_lift():
    source = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
    _, result = apply_technical(source, analyze_technical(source, mode="balanced"))
    assert np.array_equal(result[:, :, 0], result[:, :, 1])
    assert np.array_equal(result[:, :, 1], result[:, :, 2])
    assert np.all(np.diff(result[0, :, 0].astype(np.int16)) >= 0)
    assert result[0, 0].tolist() == [0, 0, 0]
    assert result[0, -1].tolist() == [255, 255, 255]
    assert np.all(result >= source)
    assert np.all(result.astype(float) <= 1.4 * source + .501)
    assert analyze_technical(source)["dose"] == 0


@pytest.mark.parametrize("rgb_mask", [(1, 0, 0), (0, 1, 0), (0, 0, 1),
                                      (1, 1, 0), (1, 0, 1), (0, 1, 1)])
def test_six_color_ramps_monotone_and_no_new_endpoint_or_out_of_gain(rgb_mask):
    ramp = np.arange(256, dtype=np.uint8)
    source = (ramp[None, :, None] * np.asarray(rgb_mask, dtype=np.uint8)).repeat(5, axis=0)
    meta, result = apply_technical(source, analyze_technical(source, mode="balanced"))
    assert result.dtype == np.uint8 and result.shape == source.shape
    assert np.all(np.diff(result.astype(np.int16), axis=1) >= 0)
    assert np.all(result >= source)
    assert np.all(result.astype(float) <= 1.4 * source + .501)
    assert not np.any(np.any(result == 255, axis=-1) & ~np.any(source == 255, axis=-1))
    assert meta["executor"]["new_black_pixel_positions"] == 0
    assert meta["executor"]["new_full_pixel_positions"] == 0


def test_extremely_dark_colors_keep_nonblack_and_zero_channels():
    colors = np.array([[1, 0, 0], [0, 0, 1], [1, 1, 0], [2, 1, 0],
                       [255, 0, 0], [255, 128, 64], [255, 255, 255]], dtype=np.uint8)
    source = np.tile(colors[None], (257, 1, 1))
    _, result = apply_technical(source, analyze_technical(source, mode="balanced"))
    assert not np.any(np.all(result == 0, axis=-1))
    assert np.all(result[source == 0] == 0)
    assert np.array_equal(result[:, 4:], source[:, 4:])


def test_black_background_does_not_make_a_dark_subject_an_automatic_exposure_target():
    source = np.zeros((100, 100, 3), dtype=np.uint8)
    source[20:80, 20:80] = [70, 48, 36]
    plan = analyze_technical(source)
    _, result = apply_technical(source, plan)
    assert plan["dose"] == 0
    assert np.array_equal(result, source)
    # Explicit manual treatment is available without pretending to infer intent.
    manual = analyze_technical(source, mode="balanced")
    assert manual["mode_semantics"] == "explicit_manual_choice"
    assert manual["dose"] > plan["dose"]


def test_normal_bright_color_source_auto_identity_and_dim_source_gets_a_bounded_lift():
    bright = np.full((50, 70, 3), [160, 135, 100], dtype=np.uint8)
    plan = analyze_technical(bright)
    assert plan["dose"] == 0
    assert np.array_equal(apply_technical(bright, plan)[1], bright)
    dim = dim_color_field()
    plan = analyze_technical(dim)
    _, result = apply_technical(dim, plan)
    assert 0 < plan["dose"] <= .70
    assert np.any(result > dim) and np.all(result >= dim)
    assert max(plan["source_stats"]["sample_size"]) <= 256


def test_bright_window_is_not_a_blanket_veto_on_broad_dark_room():
    source = np.full((100, 100, 3), [50, 38, 28], dtype=np.uint8)
    source[:20] = [255, 255, 255]
    plan = analyze_technical(source, evidence=scene("underexposed_daylight"))
    _, result = apply_technical(source, plan)
    assert 0 < plan["dose"] <= .65
    assert np.array_equal(result[:20], source[:20])
    assert np.any(result[20:] > source[20:])


def test_scene_evidence_limits_positive_doses_instead_of_forcing_identity():
    source = dim_color_field()
    for label, bound in (("night", .25), ("sunset_sunrise", .35)):
        plan = analyze_technical(source, evidence=scene(label), mode="balanced")
        assert 0 < plan["dose"] <= bound
    uncertain = analyze_technical(source, scene("daylight", "overcast"), mode="balanced")
    assert 0 < uncertain["dose"] <= .45
    invalid = analyze_technical(source, {"status": "unavailable"}, mode="balanced")
    assert 0 < invalid["dose"] <= .45
    assert analyze_technical(source, mode="balanced")["dose"] == 1


def test_identical_rows_cross_chunk_boundaries_without_seams():
    row = dim_color_field(1, 277)
    source = np.repeat(row, 387, axis=0)
    _, result = apply_technical(source, analyze_technical(source, mode="balanced"))
    for index in (1, 126, 127, 128, 129, 254, 255, 256, 257, 386):
        assert np.array_equal(result[index], result[0])


def test_curve_tampering_invalid_strength_and_invalid_mode_are_rejected():
    source = dim_color_field(8, 11)
    plan = analyze_technical(source, mode="balanced")
    changed = copy.deepcopy(plan)
    changed["tone_plan"]["curve"]["y"][3] = .1
    with pytest.raises(ValueError, match="curve|decision"):
        apply_technical(source, changed)
    for strength in (-.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="strength"):
            apply_technical(source, plan, strength)
    with pytest.raises(ValueError, match="mode"):
        analyze_technical(source, mode="portrait")


def test_existing_style_composition_keeps_technical_and_style_zero_axes_distinct():
    from src.film_style import analyze_style, compose
    source = dim_color_field(19, 23)
    _, base = apply_technical(source, analyze_technical(source, mode="balanced"))
    style_plan = analyze_style(source, "warm_film", technical_base=base,
                               technical_version=VERSION)
    _, untouched = compose(source, style_plan, technical_base=base,
                            technical_version=VERSION,
                            technical_strength=0, style_strength=0)
    _, only_base = compose(source, style_plan, technical_base=base,
                           technical_version=VERSION,
                           technical_strength=1, style_strength=0)
    assert np.array_equal(untouched, source)
    assert np.array_equal(only_base, base)


def test_auto_plan_rejects_synchronized_dose_curve_and_explanatory_tampering():
    source = dim_color_field()
    plan = analyze_technical(source)
    assert 0 < plan["dose"] <= .70
    # Matching dose and curve is insufficient: the entire auto decision must
    # remain reproducible from source pixels and recorded normalized evidence.
    dose_forgery = copy.deepcopy(plan)
    dose_forgery["dose"] = 1.
    dose_forgery["tone_plan"]["curve"] = analyze_technical(source, mode="balanced")["tone_plan"]["curve"]
    reasons_forgery = copy.deepcopy(plan)
    reasons_forgery["reasons"] = ["manual_override_that_was_never_requested"]
    stats_forgery = copy.deepcopy(plan)
    stats_forgery["source_stats"]["effective_median"] += .01
    summary_forgery = copy.deepcopy(plan)
    summary_forgery["scene_evidence"]["cap"] = 1.
    for forged in (dose_forgery, reasons_forgery, stats_forgery, summary_forgery):
        with pytest.raises(ValueError, match="decision"):
            apply_technical(source, forged)
    assert np.any(apply_technical(source, json.loads(json.dumps(plan)))[1] > source)


def test_finite_out_of_range_cosines_are_invalid_and_limit_instead_of_granting_full_dose():
    source = dim_color_field()
    for invalid_score in (-900., -1.01, 1.01, 900.):
        evidence = scene("daylight")
        evidence["views"]["full_frame"]["lighting"]["daylight"] = invalid_score
        plan = analyze_technical(source, evidence=evidence, mode="balanced")
        assert plan["normalized_evidence"] == {"status": "unavailable_or_invalid"}
        assert plan["scene_evidence"]["kind"] == "unavailable_or_invalid"
        assert 0 < plan["dose"] <= .45
        apply_technical(source, json.loads(json.dumps(plan)))
    assert analyze_technical(source, evidence=None, mode="balanced")["dose"] == 1.


def test_normalized_evidence_keeps_only_legal_cosines_and_rejects_later_evidence_changes():
    source = dim_color_field()
    evidence = scene("daylight")
    evidence["private_caller_object"] = object()
    evidence["views"]["full_frame"]["unrelated"] = float("nan")
    plan = analyze_technical(source, evidence=evidence)
    assert plan["normalized_evidence"] == scene("daylight")
    json.dumps(plan, allow_nan=False)
    apply_technical(source, json.loads(json.dumps(plan)))
    forged = copy.deepcopy(plan)
    for view in forged["normalized_evidence"]["views"].values():
        view["lighting"]["daylight"], view["lighting"]["night"] = -.1, .4
    with pytest.raises(ValueError, match="decision"):
        apply_technical(source, forged)
