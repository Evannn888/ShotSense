"""Synthetic numerical and tamper contracts; no photograph or model execution."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import technical_manual as manual


X = [0.0, 0.02, 0.08, 0.20, 0.38, 0.58, 0.78, 0.92, 1.0]
Y = [0.0, 0.04, 0.16, 0.34, 0.55, 0.73, 0.84, 0.93, 1.0]


def asymmetric_source(height=259, width=37):
    yy, xx = np.indices((height, width))
    return np.stack(((19 + 3 * xx + yy) % 256,
                     (7 + xx + 5 * yy) % 256,
                     (31 + 7 * xx + 2 * yy) % 256), axis=-1).astype(np.uint8)


def pixel_sha(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def scalar_reference(rgb, strength):
    """Independent float64 scalar definition; allow only final-code FP ties."""
    output = np.empty_like(rgb)
    for index in np.ndindex(rgb.shape[:2]):
        original = rgb[index].astype(np.float64)
        luma = float(np.dot(original / 255.0, [0.2126, 0.7152, 0.0722]))
        target = luma + strength * (float(np.interp(luma, X, Y)) - luma)
        gain = target / max(luma, 1e-8)
        ceiling_codes = 255.0 if max(original) == 255 else 254.0
        gain = min(gain, ceiling_codes / max(float(max(original)), 255e-8))
        value = np.floor(np.clip(original * gain, 0, 255) + 0.5).astype(np.uint8)
        new_black = not np.any(value) and np.any(original)
        new_full = max(value) == 255 and max(original) != 255
        output[index] = original.astype(np.uint8) if new_black or new_full else value
    return output


def test_exact_frozen_endpoint_is_manual_and_uses_current_executor():
    source = asymmetric_source(3, 7)
    plan = manual.analyze_manual(source)
    assert list(manual.CURVE_X) == X
    assert list(manual.CURVE_Y) == Y
    assert manual.MODE == plan["mode"] == "explicit_manual_stronger"
    assert manual.DOSE == plan["dose"] == 1.0
    assert manual.MAX_GAIN == plan["max_encoded_rgb_gain"] == 2.0
    assert plan["mode_semantics"] == "explicit_manual_choice"
    assert plan["tone_plan"]["curve"] == {
        "x": X, "y": Y, "interpolation": "piecewise-linear"}
    slopes = np.diff(Y) / np.diff(X)
    assert np.min(slopes) > 0
    assert np.max(np.asarray(Y[1:]) / X[1:]) == 2.0
    assert np.all(np.asarray(Y) >= X)
    executor = Path(__file__).resolve().parents[3] / "src/global_tone.py"
    assert hashlib.sha256(executor.read_bytes()).hexdigest() == plan["executor_sha256"]
    assert not ({"scene_evidence", "source_stats", "model", "white_balance"} & set(plan))


def test_json_roundtrip_zero_identity_hashes_independent_arrays_and_no_mutation():
    source = asymmetric_source()
    before = source.copy()
    plan = json.loads(json.dumps(manual.analyze_manual(source), allow_nan=False))
    plan_before = copy.deepcopy(plan)
    meta, output = manual.apply_manual(source, plan, strength=0)
    assert np.array_equal(output, before)
    assert np.array_equal(source, before)
    assert not np.shares_memory(source, output)
    assert plan == plan_before
    assert meta["identity"]
    assert meta["source_sha256"] == meta["output_sha256"] == pixel_sha(source)
    assert meta["effective_dose"] == 0.0
    assert meta["executor"]["strength"] == 0.0


@pytest.mark.parametrize("strength", [0.0, 0.27, 0.5, 1.0])
def test_asymmetric_independent_scalar_reference_and_quantized_gain_bound(strength):
    source = asymmetric_source(19, 23)
    before = source.copy()
    meta, result = manual.apply_manual(source, manual.analyze_manual(source), strength)
    reference = scalar_reference(source, strength)
    # Literal float64 versus executor float32 may straddle a final .5-code tie.
    assert np.abs(result.astype(np.int16) - reference.astype(np.int16)).max() <= 1
    assert np.array_equal(source, before)
    assert np.all(result >= source)
    assert np.all(result.astype(np.float64) <= (1.0 + strength) * source + 0.501)
    assert meta["output_sha256"] == pixel_sha(result)
    assert meta["executor"]["working_base_sha256"] == pixel_sha(source)
    assert meta["executor"]["source_sha256"] == pixel_sha(source)


def test_full_gray_ramp_monotone_neutral_and_exact_black_white():
    source = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
    _, result = manual.apply_manual(source, manual.analyze_manual(source))
    assert np.array_equal(result[..., 0], result[..., 1])
    assert np.array_equal(result[..., 1], result[..., 2])
    assert np.all(np.diff(result[0, :, 0].astype(np.int16)) >= 0)
    assert result[0, 0].tolist() == [0, 0, 0]
    assert result[0, 255].tolist() == [255, 255, 255]
    assert np.all(result >= source)
    assert np.all(result.astype(np.float64) <= 2.0 * source + 0.501)
    # This endpoint deliberately lifts gray too; there is no auto near-gray gate.
    assert result[0, 20, 0] == 40


@pytest.mark.parametrize("mask", [(1, 0, 0), (0, 1, 0), (0, 0, 1),
                                  (1, 1, 0), (1, 0, 1), (0, 1, 1)])
def test_six_full_color_ramps_monotone_zero_channels_and_endpoints(mask):
    source = np.arange(256, dtype=np.uint8)[None, :, None] * np.array(mask, dtype=np.uint8)
    meta, result = manual.apply_manual(source, manual.analyze_manual(source))
    assert np.all(np.diff(result.astype(np.int16), axis=1) >= 0)
    assert np.all(result[source == 0] == 0)
    assert np.all(result >= source)
    assert np.all(result.astype(np.float64) <= 2.0 * source + 0.501)
    assert np.array_equal(result[0, 0], source[0, 0])
    assert np.array_equal(result[0, 255], source[0, 255])
    assert meta["executor"]["new_black_pixel_positions"] == 0
    assert meta["executor"]["new_full_pixel_positions"] == 0


def test_strength_axis_is_monotone_and_headroom_keeps_existing_saturated_pixels():
    source = asymmetric_source()
    source[0, :7] = [[0, 0, 0], [1, 0, 0], [0, 1, 2], [254, 83, 2],
                     [255, 0, 0], [255, 118, 7], [255, 255, 255]]
    plan = manual.analyze_manual(source)
    previous = source
    for strength in (0.0, 0.25, 0.5, 0.75, 1.0):
        meta, result = manual.apply_manual(source, plan, strength)
        assert result.shape == source.shape and result.dtype == np.uint8
        assert np.all(result >= previous)
        assert np.array_equal(result[0, 3:7], source[0, 3:7])
        new_black = np.all(result == 0, axis=-1) & ~np.all(source == 0, axis=-1)
        new_full = np.any(result == 255, axis=-1) & ~np.any(source == 255, axis=-1)
        assert not new_black.any() and not new_full.any()
        assert meta["executor"]["new_black_pixel_positions"] == int(new_black.sum())
        assert meta["executor"]["new_full_pixel_positions"] == int(new_full.sum())
        previous = result


def test_chunk_boundaries_and_noncontiguous_pixels_have_identical_semantics():
    row = asymmetric_source(1, 277)
    source = np.repeat(row, 387, axis=0)
    _, result = manual.apply_manual(source, manual.analyze_manual(source))
    for index in (0, 1, 126, 127, 128, 129, 254, 255, 256, 257, 386):
        assert np.array_equal(result[index], result[0])
    strided = asymmetric_source(271, 83)[::2, ::2]
    assert not strided.flags.c_contiguous
    contiguous = np.ascontiguousarray(strided)
    assert manual.analyze_manual(strided) == manual.analyze_manual(contiguous)
    plan = manual.analyze_manual(strided)
    assert plan["source"]["sha256"] == pixel_sha(contiguous)
    assert np.array_equal(manual.apply_manual(strided, plan)[1],
                          manual.apply_manual(contiguous, plan)[1])


def test_asymmetric_source_pixel_order_and_dimensions_are_bound_even_at_zero():
    source = asymmetric_source(7, 13)
    plan = manual.analyze_manual(source)
    changed = source.copy()
    changed[2, 3, 0] ^= 1
    same_bytes_new_shape = source.reshape(13, 7, 3)
    assert pixel_sha(same_bytes_new_shape) == pixel_sha(source)
    for other in (changed, source[:, ::-1], source[..., ::-1], same_bytes_new_shape):
        with pytest.raises(ValueError, match="source hash/size"):
            manual.apply_manual(other, plan, strength=0)


@pytest.mark.parametrize("strength", [-0.01, 1.01, float("nan"), float("inf"),
                                      -float("inf"), True, np.bool_(False),
                                      "0.5", None, np.array(0.5)])
def test_strength_must_be_a_finite_real_scalar_in_unit_interval(strength):
    source = asymmetric_source(2, 3)
    with pytest.raises(ValueError, match="strength"):
        manual.apply_manual(source, manual.analyze_manual(source), strength)


def test_valid_numpy_strength_is_normalized_to_json_float():
    source = asymmetric_source(2, 3)
    meta, _ = manual.apply_manual(source, manual.analyze_manual(source), np.float32(0.5))
    assert type(meta["strength"]) is float
    json.dumps(meta, allow_nan=False)


@pytest.mark.parametrize("bad", [np.zeros((2, 3, 3), dtype=np.float32),
                                 np.zeros((2, 3, 4), dtype=np.uint8),
                                 np.zeros((0, 3, 3), dtype=np.uint8),
                                 np.zeros((2, 3), dtype=np.uint8), None])
def test_invalid_source_is_rejected_at_both_interfaces(bad):
    valid = asymmetric_source(2, 3)
    plan = manual.analyze_manual(valid)
    with pytest.raises(ValueError):
        manual.analyze_manual(bad)
    with pytest.raises(ValueError):
        manual.apply_manual(bad, plan, strength=0)


def test_complete_canonical_plan_rejects_field_tampering_and_added_deleted_data():
    source = asymmetric_source(5, 7)
    plan = manual.analyze_manual(source)
    edits = [
        ("mode", "auto"), ("dose", 0.5), ("max_encoded_rgb_gain", 1.4),
        ("rules_sha256", "0" * 64), ("executor_sha256", "0" * 64),
        ("executor_version", "other"), ("executor_path", "other.py"),
        ("semantics", "automatic face relighting"),
        ("mode_semantics", "source_distribution_heuristic"),
        ("schema_version", True), ("extra_evidence", {"status": "available"}),
    ]
    for key, value in edits:
        forged = copy.deepcopy(plan)
        forged[key] = value
        with pytest.raises(ValueError, match="canonical"):
            manual.apply_manual(source, forged, strength=0)
    for key in plan:
        forged = copy.deepcopy(plan)
        del forged[key]
        with pytest.raises(ValueError):
            manual.apply_manual(source, forged)
    for key in ("reasons", "suggestion", "curve", "source", "domain"):
        forged = copy.deepcopy(plan)
        del forged["tone_plan"][key]
        with pytest.raises(ValueError, match="canonical"):
            manual.apply_manual(source, forged)


def test_synchronized_dose_curve_and_nested_source_forgery_are_rejected():
    source = asymmetric_source(5, 7)
    plan = manual.analyze_manual(source)
    synchronized = copy.deepcopy(plan)
    synchronized["dose"] = 0.5
    synchronized["tone_plan"]["curve"]["y"] = [x + 0.5 * (y - x) for x, y in zip(X, Y)]
    # Even a monotone, bounded, endpoint-preserving alternate curve is forbidden.
    alternate = copy.deepcopy(plan)
    alternate["tone_plan"]["curve"]["y"][4] = 0.54
    changed_x = copy.deepcopy(plan)
    changed_x["tone_plan"]["curve"]["x"][4] = 0.37
    nested_source = copy.deepcopy(plan)
    nested_source["tone_plan"]["source"]["sha256"] = "0" * 64
    rationale = copy.deepcopy(plan)
    rationale["tone_plan"]["reasons"] = ["unrecorded_override"]
    for forged in (synchronized, alternate, changed_x, nested_source, rationale):
        with pytest.raises(ValueError, match="canonical"):
            manual.apply_manual(source, forged)


@pytest.mark.parametrize("location", ["dose", "curve", "size", "extra"])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_plan_data_is_rejected_including_zero_strength(location, invalid):
    source = asymmetric_source(2, 3)
    plan = manual.analyze_manual(source)
    if location == "curve":
        plan["tone_plan"]["curve"]["y"][4] = invalid
    elif location == "size":
        plan["source"]["size"][0] = invalid
    else:
        plan[location] = invalid
    with pytest.raises(ValueError, match="finite and JSON-safe"):
        manual.apply_manual(source, plan, strength=0)


def test_executor_and_in_memory_rule_drift_fail_before_application(monkeypatch):
    source = asymmetric_source(2, 3)
    plan = manual.analyze_manual(source)
    with monkeypatch.context() as patch:
        patch.setattr(manual, "_executor_file_sha", lambda: "0" * 64)
        with pytest.raises(ValueError, match="executor hash"):
            manual.analyze_manual(source)
        with pytest.raises(ValueError, match="executor hash"):
            manual.apply_manual(source, plan, strength=0)
    with monkeypatch.context() as patch:
        patch.setattr(manual, "DOSE", 0.5)
        with pytest.raises(ValueError, match="rules hash"):
            manual.apply_manual(source, plan)


def test_actual_executor_is_called_with_the_recomputed_plan(monkeypatch):
    source = asymmetric_source(5, 7)
    plan = manual.analyze_manual(source)
    calls = []
    original_executor = manual.apply_tone
    def spy(rgb, tone_plan, strength=1.0):
        calls.append((rgb is source, copy.deepcopy(tone_plan), strength))
        return original_executor(rgb, tone_plan, strength=strength)
    monkeypatch.setattr(manual, "apply_tone", spy)
    meta, result = manual.apply_manual(source, json.loads(json.dumps(plan)), strength=0.5)
    assert calls == [(True, plan["tone_plan"], 0.5)]
    assert meta["executor"]["version"] == "global-tone-v1"
    assert meta["executor"]["row_chunk"] == 128
    assert meta["output_sha256"] == pixel_sha(result)
