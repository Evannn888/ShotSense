"""Deterministic, source-bound global tone candidate for rendered display-sRGB pixels."""
from __future__ import annotations

import hashlib

import numpy as np

from src.adaptive_lut import validate_rgb

VERSION = 'global-tone-v1'
COLOR_DOMAIN = 'display-sRGB encoded channel values; weighted encoded-luma proxy, not physical EV'
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
ROW_CHUNK = 128


def _hash(rgb: np.ndarray) -> str:
    digest = hashlib.sha256()
    if rgb.flags.c_contiguous:
        digest.update(memoryview(rgb))
    else:
        for row in rgb:
            digest.update(memoryview(np.ascontiguousarray(row)))
    return digest.hexdigest()


_LIGHTING_LABELS = ('daylight', 'overcast', 'sunset_sunrise', 'night',
                    'indoor_artificial', 'indoor_natural', 'underexposed_daylight')


def _scene_restriction(evidence):
    """Validate scene_policy evidence and return a conservative intent restriction."""
    if evidence is None:
        return None, 'not_supplied'
    if not isinstance(evidence, dict) or evidence.get('status') != 'available':
        return 'invalid_or_unavailable_scene_evidence', None
    views = evidence.get('views')
    if not isinstance(views, dict):
        return 'invalid_or_unavailable_scene_evidence', None
    scores = []
    for name in ('full_frame', 'center_crop'):
        view = views.get(name)
        lighting = view.get('lighting') if isinstance(view, dict) else None
        if not isinstance(lighting, dict) or any(label not in lighting for label in _LIGHTING_LABELS):
            return 'invalid_or_unavailable_scene_evidence', None
        values = []
        for label in _LIGHTING_LABELS:
            value = lighting[label]
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value)):
                return 'invalid_or_unavailable_scene_evidence', None
            values.append(float(value))
        scores.append(dict(zip(_LIGHTING_LABELS, values)))
    ranks = [sorted(view, key=view.get, reverse=True) for view in scores]
    if all(rank[0] == 'night' for rank in ranks):
        return 'night_scene_preserved', 'night'
    if any(max(view.values()) - view['sunset_sunrise'] <= 0.04 for view in scores):
        return 'sunset_silhouette_preserved', 'sunset'
    if (ranks[0][0] != ranks[1][0]
            or 'underexposed_daylight' in [rank[0] for rank in ranks]
            or any(view[rank[0]] - view[rank[1]] < 0.015 for view, rank in zip(scores, ranks))):
        return 'uncertain_lighting_preserved', 'uncertain'
    return None, 'available'


def _sample(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    return rgb[::max(1, (h + 255) // 256), ::max(1, (w + 255) // 256)].astype(np.float32) / 255.0


def _curve(shadow_lift: float = 0.0, midtone_lift: float = 0.0,
           shoulder_compression: float = 0.0) -> tuple[list[float], list[float]]:
    """Build a small fixed-anchor curve; all controls are bounded to preserve positive slope."""
    x = [0.0, 0.02, 0.08, 0.20, 0.38, 0.58, 0.78, 0.92, 0.98, 1.0]
    xx = np.asarray(x, dtype=np.float64)
    # Smooth, localized contributions keep controls interpretable and endpoints fixed.
    shadow = np.exp(-((xx - 0.12) / 0.16) ** 2) * (1 - xx) ** 1.4
    mid = np.sin(np.pi * xx) ** 2
    shoulder = np.maximum(0.0, (xx - 0.58) / 0.42) ** 1.7 * (1 - xx)
    y = xx + shadow_lift * shadow + midtone_lift * mid - shoulder_compression * shoulder
    y[0], y[-1] = 0.0, 1.0
    return x, np.clip(y, 0.0, 1.0).tolist()


def _check_curve(x, y) -> tuple[np.ndarray, np.ndarray]:
    if (not isinstance(x, list) or not isinstance(y, list) or len(x) != len(y)
            or len(x) < 2 or len(x) > 64):
        raise ValueError('Plan curve must contain matching x/y lists')
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    if (not np.isfinite(xx).all() or not np.isfinite(yy).all()
            or (xx < 0).any() or (xx > 1).any() or (yy < 0).any() or (yy > 1).any()
            or xx[0] != 0 or xx[-1] != 1 or yy[0] != 0 or yy[-1] != 1
            or (np.diff(xx) <= 0).any() or (np.diff(yy) <= 0).any()):
        raise ValueError('Plan curve must be finite, strictly increasing, and anchored at 0/1')
    return xx, yy


def analyze_tone(rgb, evidence=None):
    """Return a JSON-serializable, immutable-by-convention plan bound to this source image."""
    validate_rgb(rgb)
    evidence_reason, evidence_kind = _scene_restriction(evidence)
    sample = _sample(rgb)
    luminance = sample @ LUMA
    q10, q30, q50, q90 = [float(v) for v in np.percentile(luminance, [10, 30, 50, 90])]
    shadow_fraction = float((luminance < 0.18).mean())
    clipped_fraction = float((sample.max(axis=-1) >= 254.5 / 255).mean())
    reasons = []
    suggestion = 'identity'
    controls = (0.0, 0.0, 0.0)
    if evidence_reason:
        reasons.append(evidence_reason)
    elif q50 < 0.06:
        reasons.append('very_dark_source_preserved')
    elif q50 < 0.17 and q90 < 0.82 and clipped_fraction < 0.005 and shadow_fraction > 0.45:
        # Conservative distribution rule; avoids targeting a universal mean or lifting night scenes.
        controls = (0.010, 0.014, 0.018)
        suggestion = 'restrained_shadow_midtone_lift_with_highlight_shoulder'
        reasons.append('low_median_and_limited_highlights')
    else:
        reasons.append('no_clear_global_tone_need')
    x, y = _curve(*controls)
    plan = {
        'version': VERSION,
        'source': {'sha256': _hash(rgb), 'size': [int(rgb.shape[1]), int(rgb.shape[0])]},
        'domain': COLOR_DOMAIN,
        'curve': {'x': x, 'y': y, 'interpolation': 'piecewise-linear'},
        'controls': {'shadow_lift': controls[0], 'midtone_lift': controls[1],
                     'shoulder_compression': controls[2]},
        'suggestion': suggestion,
        'reasons': reasons,
        'source_stats': {'sample_size': [int(sample.shape[1]), int(sample.shape[0])],
                         'encoded_luma_q10': q10, 'encoded_luma_q30': q30,
                         'encoded_luma_q50': q50, 'encoded_luma_q90': q90,
                         'shadow_fraction_below_0_18': shadow_fraction,
                         'near_full_fraction': clipped_fraction},
        'automatic_rule': 'Lift only when sampled encoded-luma q50 is at least 0.06 and below 0.17, q90<0.82, near-full<0.005, and shadow fraction>0.45; explicit night/sunset/uncertain-lighting or invalid supplied evidence yields identity. This is not physical exposure/EV.',
        'scene_evidence': evidence_kind,
    }
    return plan


def apply_tone(rgb, plan, strength=1.0, source_rgb=None):
    """Apply a source-bound plan via common RGB gain, quantize once, and guard endpoints.

    ``source_rgb`` is an explicit lineage assertion for a working image derived from the
    analyzed source (for example, a bounded color-adjusted base). The plan is validated
    against it; the working image must have the same dimensions. Omitting it requires
    ``rgb`` itself to match the plan exactly.
    """
    validate_rgb(rgb)
    if source_rgb is not None:
        validate_rgb(source_rgb)
        if source_rgb.shape != rgb.shape:
            raise ValueError('Working image and analysis source dimensions differ')
        validation_source = source_rgb
    else:
        validation_source = rgb
    if (isinstance(strength, (bool, np.bool_)) or not isinstance(strength, (int, float, np.integer, np.floating))
            or not np.isfinite(strength) or not 0 <= strength <= 1):
        raise ValueError('Strength must be finite and between 0 and 1')
    if not isinstance(plan, dict) or plan.get('version') != VERSION:
        raise ValueError('Unsupported global-tone plan version')
    source = plan.get('source')
    if (not isinstance(source, dict) or source.get('sha256') != _hash(validation_source)
            or source.get('size') != [int(validation_source.shape[1]), int(validation_source.shape[0])]):
        raise ValueError('Plan source hash/size does not match input')
    if plan.get('domain') != COLOR_DOMAIN:
        raise ValueError('Unsupported global-tone color domain')
    curve = plan.get('curve')
    if not isinstance(curve, dict) or curve.get('interpolation') != 'piecewise-linear':
        raise ValueError('Unsupported global-tone curve')
    xx, yy = _check_curve(curve.get('x'), curve.get('y'))
    if not isinstance(plan.get('suggestion'), str) or not isinstance(plan.get('reasons'), list):
        raise ValueError('Malformed plan rationale')
    # JSON round-trip is the supported interchange contract; no source mutation or cumulative edits.
    output = rgb.copy()
    endpoint_reference = validation_source
    attempted_black = attempted_full = restored_positions = 0
    if strength > 0:
        for row in range(0, rgb.shape[0], ROW_CHUNK):
            original = rgb[row:row + ROW_CHUNK]
            pix = original.astype(np.float32) / 255.0
            lum = pix @ LUMA
            mapped = np.interp(lum, xx, yy).astype(np.float32)
            target = lum + (mapped - lum) * float(strength)
            gain = target / np.maximum(lum, 1e-8)
            ceiling = np.where(np.any(original == 255, axis=-1), 1.0, 254.0 / 255.0)
            gain = np.minimum(gain, ceiling / np.maximum(np.max(pix, axis=-1), 1e-8))
            quantized = (np.clip(pix * gain[..., None], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            reference = endpoint_reference[row:row + ROW_CHUNK]
            bad_black = np.all(quantized == 0, axis=-1) & ~np.all(reference == 0, axis=-1)
            bad_full = np.any(quantized == 255, axis=-1) & ~np.any(reference == 255, axis=-1)
            bad = bad_black | bad_full
            attempted_black += int(bad_black.sum())
            attempted_full += int(bad_full.sum())
            restored_positions += int(bad.sum())
            quantized[bad] = reference[bad]
            output[row:row + ROW_CHUNK] = quantized
    n = int(rgb.shape[0] * rgb.shape[1])
    final_black = final_full = 0
    for row in range(0, rgb.shape[0], ROW_CHUNK):
        final = output[row:row + ROW_CHUNK]
        reference = endpoint_reference[row:row + ROW_CHUNK]
        final_black += int((np.all(final == 0, axis=-1) & ~np.all(reference == 0, axis=-1)).sum())
        final_full += int((np.any(final == 255, axis=-1) & ~np.any(reference == 255, axis=-1)).sum())
    unchanged_from_working = np.array_equal(output, rgb)
    meta = {
        'version': VERSION, 'source_sha256': source['sha256'],
        'working_base_sha256': _hash(rgb), 'output_sha256': _hash(output),
        'size': source['size'], 'strength': float(strength), 'domain': COLOR_DOMAIN,
        'row_chunk': ROW_CHUNK, 'quantization': 'single uint8 round-to-nearest after common RGB gain',
        'new_black_pixel_positions': final_black, 'new_full_pixel_positions': final_full,
        'attempted_new_black_pixel_positions': attempted_black,
        'attempted_new_full_pixel_positions': attempted_full,
        'endpoint_guard_restored_positions': restored_positions,
        'source_relative_new_endpoint_fraction': float((final_black + final_full) / n),
        'identity': bool(unchanged_from_working),
        'identity_reference': 'working_base',
        'semantics': 'Global monotone display-sRGB encoded-luma curve with common RGB gain and channel headroom; source identifies analyzed lineage, working_base identifies pixels transformed. Encoded-luma is not physical EV or recovered scene radiance.',
    }
    return meta, output
