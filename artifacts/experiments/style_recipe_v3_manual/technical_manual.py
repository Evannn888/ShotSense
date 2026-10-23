"""An explicit manual display-sRGB lift using the unchanged global-tone executor.

This experiment has one fixed endpoint and no automatic decision or model. The
entire JSON plan is recomputed from the exact input before every application.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from src.adaptive_lut import validate_rgb
from src.global_tone import apply_tone, COLOR_DOMAIN, VERSION as TONE_VERSION


VERSION = "technical-manual-v1.0.0"
MODE = "explicit_manual_stronger"
DOSE = 1.0
CURVE_X = (0.0, 0.02, 0.08, 0.20, 0.38, 0.58, 0.78, 0.92, 1.0)
CURVE_Y = (0.0, 0.04, 0.16, 0.34, 0.55, 0.73, 0.84, 0.93, 1.0)
MAX_GAIN = 2.0
EXECUTOR_PATH = "src/global_tone.py"
EXECUTOR_SHA256 = "d9dbe25b191198026290008d6553c4589173c4b82509bf84ab00b92a28a2f530"
_ROOT = Path(__file__).resolve().parents[3]
_REASON = "explicit_manual_choice_not_an_underexposure_judgment"
_SEMANTICS = (
    "Explicit manual global display-sRGB encoded-luma lift with common RGB gain "
    "and channel headroom. No automatic choice, model, scene evidence, WB, face "
    "relighting, physical EV, highlight recovery, denoising or sharpening."
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _json_sha(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _rules_document():
    return {
        "mode": MODE,
        "dose": DOSE,
        "curve": {"x": list(CURVE_X), "y": list(CURVE_Y),
                  "interpolation": "piecewise-linear"},
        "max_prequantization_encoded_rgb_gain": MAX_GAIN,
        "strength_interval": [0.0, 1.0],
        "input": "opaque uint8 RGB display-sRGB; original source only",
        "domain": COLOR_DOMAIN,
        "executor_version": TONE_VERSION,
        "executor_path": EXECUTOR_PATH,
        "executor_sha256": EXECUTOR_SHA256,
        "reason": _REASON,
        "semantics": _SEMANTICS,
    }


RULES_SHA256 = _json_sha(_rules_document())


def _pixel_sha(rgb):
    digest = hashlib.sha256()
    for top in range(0, rgb.shape[0], 128):
        digest.update(memoryview(np.ascontiguousarray(rgb[top:top + 128])))
    return digest.hexdigest()


def _executor_file_sha():
    return hashlib.sha256((_ROOT / EXECUTOR_PATH).read_bytes()).hexdigest()


def _check_frozen_rules_and_executor():
    if _json_sha(_rules_document()) != RULES_SHA256:
        raise ValueError("Manual rules no longer match the frozen rules hash")
    if _executor_file_sha() != EXECUTOR_SHA256:
        raise ValueError("Manual executor does not match the frozen executor hash")


def _strength(value):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0):
        raise ValueError("strength must be finite and between 0 and 1")
    return float(value)


def analyze_manual(source):
    """Return the fixed manual endpoint plan bound to these exact RGB8 pixels.

    No histogram, scene classification or exposure-need decision is made. The
    caller must explicitly choose this manual endpoint.
    """
    validate_rgb(source)
    _check_frozen_rules_and_executor()
    binding = {"sha256": _pixel_sha(source),
               "size": [int(source.shape[1]), int(source.shape[0])]}
    tone_plan = {
        "version": TONE_VERSION,
        "source": {"sha256": binding["sha256"], "size": list(binding["size"])},
        "domain": COLOR_DOMAIN,
        "curve": {"x": list(CURVE_X), "y": list(CURVE_Y),
                  "interpolation": "piecewise-linear"},
        "suggestion": MODE,
        "reasons": [_REASON],
    }
    return {
        "schema_version": 1,
        "version": VERSION,
        "mode": MODE,
        "mode_semantics": "explicit_manual_choice",
        "source": binding,
        "dose": DOSE,
        "max_encoded_rgb_gain": MAX_GAIN,
        "rules_sha256": RULES_SHA256,
        "executor_sha256": EXECUTOR_SHA256,
        "executor_version": TONE_VERSION,
        "executor_path": EXECUTOR_PATH,
        "tone_plan": tone_plan,
        "semantics": _SEMANTICS,
    }


def apply_manual(source, plan, strength=1.0):
    """Apply the frozen endpoint only to its exact original source.

    Full canonical equality is mandatory, including at zero strength. Plan
    hashes identify reproducible data; they are not signatures that authorize
    an edited curve, dose, explanation, source or extra field.
    """
    validate_rgb(source)
    strength = _strength(strength)
    if not isinstance(plan, dict) or plan.get("version") != VERSION:
        raise ValueError("Unsupported manual plan version")
    try:
        serialized = _canonical(plan)
    except (TypeError, ValueError) as error:
        raise ValueError("Manual plan must be finite and JSON-safe") from error
    expected = analyze_manual(source)
    if plan.get("source") != expected["source"]:
        raise ValueError("Manual plan source hash/size does not match input")
    if serialized != _canonical(expected):
        raise ValueError("Manual plan differs from the complete frozen canonical plan")
    # Always execute the recomputed plan, never an untrusted caller sub-object.
    executor_meta, output = apply_tone(source, expected["tone_plan"], strength=strength)
    meta = {
        "version": VERSION,
        "mode": MODE,
        "mode_semantics": "explicit_manual_choice",
        "dose": DOSE,
        "strength": strength,
        "effective_dose": DOSE * strength,
        "max_encoded_rgb_gain": MAX_GAIN,
        "source_sha256": expected["source"]["sha256"],
        "size": list(expected["source"]["size"]),
        "output_sha256": _pixel_sha(output),
        "rules_sha256": RULES_SHA256,
        "executor_sha256": EXECUTOR_SHA256,
        "plan_sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
        "executor": executor_meta,
        "identity": bool(np.array_equal(output, source)),
        "semantics": _SEMANTICS,
    }
    return meta, output
