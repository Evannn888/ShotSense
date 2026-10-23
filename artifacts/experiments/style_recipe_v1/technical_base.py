"""Isolated, bounded display-sRGB readability base; no WB or learned model.

Rules were accepted and frozen by root before the new RAW technical/style run. Auto is
a limited source-distribution heuristic. Balanced and mood are explicit manual
choices, not claims that the photograph is underexposed. The production tone
executor supplies source binding, monotonic-curve validation, row chunks and
endpoint protection. This module does not change that executor.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from src.adaptive_lut import validate_rgb
from src.global_tone import apply_tone, COLOR_DOMAIN, VERSION as TONE_VERSION


VERSION = "technical-base-v1.0.1"
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
CURVE_X = (0., .02, .08, .20, .38, .58, .78, .92, 1.)
CURVE_Y = (0., .026, .112, .260, .445, .620, .790, .920, 1.)
MAX_GAIN = 1.40
RULES = {
    "curve_x": list(CURVE_X), "curve_y": list(CURVE_Y), "max_encoded_rgb_gain": MAX_GAIN,
    "sample_edge_limit": 256, "near_gray_p95_channel_range_codes": 2.,
    "dark_luma_below": .035, "max_dark_fraction": .40,
    "midtone_interval": [.04, .55], "min_midtone_fraction": .45,
    "effective_interval": [.035, .85], "normal_effective_median": .30,
    "auto_dose_denominator": .18, "auto_missing_scene_cap": .70,
    "highlight_luma_above": .85, "highlight_fraction_limit": .08, "highlight_dose_cap": .65,
    "balanced_manual_dose": 1., "mood_manual_dose": .30,
    "night_cap": .25, "sunset_cap": .35, "uncertain_cap": .45,
    "scene_top_gap": .015, "sunset_margin": .04,
}
LIGHTING_LABELS = ("daylight", "overcast", "sunset_sunrise", "night",
                   "indoor_artificial", "indoor_natural", "underexposed_daylight")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


RULES_SHA256 = hashlib.sha256(_canonical(RULES).encode()).hexdigest()
EXECUTOR_SHA256 = hashlib.sha256(
    (Path(__file__).resolve().parents[3] / "src/global_tone.py").read_bytes()).hexdigest()


def _pixel_sha(rgb):
    digest = hashlib.sha256()
    for top in range(0, rgb.shape[0], 128):
        digest.update(memoryview(np.ascontiguousarray(rgb[top:top + 128])))
    return digest.hexdigest()


def _number(value, label):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(float(value)) or not 0. <= float(value) <= 1.):
        raise ValueError(label + " must be finite and between 0 and 1")
    return float(value)


def _source_stats(rgb):
    h, w = rgb.shape[:2]
    sample = rgb[::max(1, math.ceil(h / 256)), ::max(1, math.ceil(w / 256))]
    pixels = sample.astype(np.float32) / 255.
    luma = pixels @ LUMA
    effective = luma[(luma >= .035) & (luma <= .85)]
    return {
        "sample_size": [int(sample.shape[1]), int(sample.shape[0])],
        "encoded_luma_q10_q50_q90": [float(x) for x in np.percentile(luma, [10, 50, 90])],
        "channel_range_p95_codes": float(np.percentile(np.ptp(sample.astype(np.int16), axis=-1), 95)),
        "dark_fraction": float((luma < .035).mean()),
        "midtone_fraction": float(((luma >= .04) & (luma <= .55)).mean()),
        "highlight_fraction": float((luma > .85).mean()),
        "effective_fraction": float(len(effective) / luma.size),
        "effective_median": float(np.median(effective)) if len(effective) else None,
    }


def _normalize_evidence(evidence):
    """Keep only legal source cosines; malformed inputs become a safe marker.

    This records reproducible decision inputs, not a recognizer signature.
    Arbitrary caller metadata and non-JSON numbers do not persist.
    """
    if evidence is None:
        return None
    invalid = {"status": "unavailable_or_invalid"}
    if not isinstance(evidence, dict) or evidence.get("status") != "available":
        return invalid
    views = evidence.get("views")
    if not isinstance(views, dict):
        return invalid
    scores = []
    for name in ("full_frame", "center_crop"):
        view = views.get(name)
        lighting = view.get("lighting") if isinstance(view, dict) else None
        if not isinstance(lighting, dict):
            return invalid
        values = {}
        for label in LIGHTING_LABELS:
            value = lighting.get(label)
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not math.isfinite(float(value)) or not -1. <= float(value) <= 1.):
                return invalid
            values[label] = float(value)
        scores.append(values)
    return {"status": "available", "views": {
        name: {"lighting": values} for name, values in zip(("full_frame", "center_crop"), scores)}}


def _scene_summary(evidence):
    normalized = _normalize_evidence(evidence)
    if normalized is None:
        return {"kind": "not_supplied", "cap": None, "meaning": "No scene model is invoked."}
    if normalized["status"] != "available":
        return {"kind": "unavailable_or_invalid", "cap": .45}
    scores = [normalized["views"][name]["lighting"] for name in ("full_frame", "center_crop")]
    ranked = [sorted(view, key=view.get, reverse=True) for view in scores]
    tops = [rank[0] for rank in ranked]
    if tops == ["night", "night"]:
        kind, cap = "night", .25
    elif any(max(view.values()) - view["sunset_sunrise"] <= .04 for view in scores):
        kind, cap = "sunset", .35
    elif (tops[0] != tops[1]
          or any(view[rank[0]] - view[rank[1]] < .015 for view, rank in zip(scores, ranked))):
        kind, cap = "uncertain", .45
    else:
        # Underexposed-daylight is deliberately eligible for a limited lift.
        kind, cap = "available_consistent", 1.
    return {"kind": kind, "cap": cap, "top_labels": tops,
            "meaning": "Source cosine evidence limits dose; it is not exposure/intent ground truth."}


def _curve_for_dose(dose):
    return {"x": list(CURVE_X),
            "y": [x + dose * (y - x) for x, y in zip(CURVE_X, CURVE_Y)],
            "interpolation": "piecewise-linear"}


def analyze_technical(rgb, evidence=None, mode="auto"):
    """Return a JSON-safe source-bound plan without running recognition or WB."""
    validate_rgb(rgb)
    if mode not in ("auto", "balanced", "mood"):
        raise ValueError("mode must be auto, balanced or mood")
    stats = _source_stats(rgb)
    reasons = []
    if mode == "balanced":
        dose = 1.
        reasons.append("explicit_manual_balanced_base_not_an_underexposure_judgment")
    elif mode == "mood":
        dose = .30
        reasons.append("explicit_manual_mood_base_not_an_underexposure_judgment")
    elif stats["channel_range_p95_codes"] <= 2.:
        dose = 0.
        reasons.append("near_gray_auto_preserved")
    elif stats["dark_fraction"] > .40:
        dose = 0.
        reasons.append("dark_dominance_does_not_establish_underexposure")
    elif stats["midtone_fraction"] < .45:
        dose = 0.
        reasons.append("insufficient_broad_midtone_support")
    elif stats["effective_median"] is None or stats["effective_median"] >= .30:
        dose = 0.
        reasons.append("normal_or_no_effective_midtone_need")
    else:
        dose = min(1., max(0., (.30 - stats["effective_median"]) / .18))
        reasons.append("broad_dim_midtones_source_heuristic")
    requested_dose = float(dose)
    normalized_evidence = _normalize_evidence(evidence)
    scene = _scene_summary(normalized_evidence)
    cap = scene["cap"]
    if mode == "auto" and cap is None:
        cap = .70
        reasons.append("auto_without_scene_evidence_limited")
    if cap is not None and dose > cap:
        dose = cap
        reasons.append("scene_dose_limited_" + scene["kind"])
    if mode == "auto" and stats["highlight_fraction"] > .08 and dose > .65:
        dose = .65
        reasons.append("bright_region_dose_limited_not_rejected")
    source = {"sha256": _pixel_sha(rgb), "size": [int(rgb.shape[1]), int(rgb.shape[0])]}
    tone_plan = {"version": TONE_VERSION, "source": source,
                 "domain": COLOR_DOMAIN, "curve": _curve_for_dose(dose),
                 "suggestion": "identity" if dose == 0 else "bounded_readability_base",
                 "reasons": reasons}
    plan = {
        "version": VERSION, "rules_sha256": RULES_SHA256,
        "executor_sha256": EXECUTOR_SHA256, "source": source,
        "mode": mode, "mode_semantics": "source_distribution_heuristic" if mode == "auto" else "explicit_manual_choice",
        "requested_dose": requested_dose, "dose": float(dose), "reasons": reasons,
        "source_stats": stats, "normalized_evidence": normalized_evidence,
        "scene_evidence": scene, "tone_plan": tone_plan,
        "max_encoded_rgb_gain": MAX_GAIN,
        "semantics": "Fixed global encoded-sRGB readability lift; camera WB unchanged. Not face relighting, physical EV, highlight recovery, neutral correction or an artistic S curve.",
    }
    _canonical(plan)
    return plan


def apply_technical(rgb, plan, strength=1.):
    """Apply only to the exact analyzed source, recomputing from that source."""
    validate_rgb(rgb)
    strength = _number(strength, "strength")
    if not isinstance(plan, dict) or plan.get("version") != VERSION:
        raise ValueError("Unsupported technical plan version")
    if plan.get("rules_sha256") != RULES_SHA256 or plan.get("executor_sha256") != EXECUTOR_SHA256:
        raise ValueError("Technical rules/executor do not match this plan")
    dose = _number(plan.get("dose"), "dose")
    if plan.get("mode") not in ("auto", "balanced", "mood"):
        raise ValueError("Invalid technical plan mode")
    expected_source = {"sha256": _pixel_sha(rgb), "size": [int(rgb.shape[1]), int(rgb.shape[0])]}
    if plan.get("source") != expected_source:
        raise ValueError("Plan source hash/size does not match input")
    # Recompute every statistic, reason, dose, scene summary and curve. A hash
    # identifies a source/ruleset; it is not a signature that makes edited plan
    # fields trustworthy. Editing both dose and curve cannot bypass auto caps.
    expected_plan = analyze_technical(rgb, evidence=plan.get("normalized_evidence"), mode=plan["mode"])
    try:
        same_plan = _canonical(plan) == _canonical(expected_plan)
    except (TypeError, ValueError) as error:
        raise ValueError("Technical plan must be finite and JSON-safe") from error
    if not same_plan:
        raise ValueError("Technical plan decision/source/evidence is inconsistent with recomputation")
    tone_plan = plan.get("tone_plan")
    if not isinstance(tone_plan, dict) or tone_plan.get("source") != plan.get("source"):
        raise ValueError("Technical source binding is malformed")
    if tone_plan.get("curve") != _curve_for_dose(dose):
        raise ValueError("Technical plan curve differs from frozen dose/curve")
    tone_meta, output = apply_tone(rgb, tone_plan, strength=strength if dose else 0.)
    meta = {
        "version": VERSION, "mode": plan["mode"], "dose": dose, "strength": strength,
        "effective_dose": dose * strength, "source_sha256": plan["source"]["sha256"],
        "output_sha256": _pixel_sha(output), "rules_sha256": RULES_SHA256,
        "plan_sha256": hashlib.sha256(_canonical(plan).encode()).hexdigest(),
        "executor": tone_meta, "identity": bool(np.array_equal(output, rgb)),
        "semantics": plan["semantics"],
    }
    return meta, output
