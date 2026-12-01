"""Source-bound, deterministic film-inspired color looks for rendered sRGB photos.

This is an isolated creative transform. It does not perform automatic white balance,
scene recognition, sharpening, grain, denoising, or detail reconstruction.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from src.adaptive_lut import validate_rgb

VERSION = 'film-style-v1'
PRESETS = ('warm_film', 'clean_film', 'teal_orange')
ROW_CHUNK = 128
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# Curves are monotone and fixed at (0, 0) and (1, 1). The preset-specific color
# recipe below supplies the palette separation; none is a named-film emulation.
_CURVES = {
    'warm_film': ([0.0, .015, .04, .10, .22, .42, .62, .80, .92, .98, 1.0],
                  [0.0, .018, .048, .116, .245, .445, .655, .825, .930, .982, 1.0]),
    'clean_film': ([0.0, .015, .04, .10, .22, .42, .62, .80, .92, .98, 1.0],
                   [0.0, .010, .034, .095, .226, .445, .682, .848, .940, .985, 1.0]),
    'teal_orange': ([0.0, .015, .04, .10, .22, .42, .62, .80, .92, .98, 1.0],
                    [0.0, .008, .030, .086, .212, .445, .700, .866, .949, .988, 1.0]),
}

_PALETTE = {
    # Values are OKLab a/b offsets; masks localize complementary shadow/highlight color.
    'warm_film': {'chroma': .055, 'shadow_a': -.003, 'shadow_b': -.008,
                  'mid_a': .004, 'mid_b': .006, 'highlight_a': .010, 'highlight_b': .020,
                  'hue_shift_deg': 2.0},
    'clean_film': {'chroma': .105, 'shadow_a': -.003, 'shadow_b': -.004,
                   'mid_a': .002, 'mid_b': .003, 'highlight_a': .003, 'highlight_b': .006,
                   'hue_shift_deg': -1.5},
    'teal_orange': {'chroma': .075, 'shadow_a': -.015, 'shadow_b': -.012,
                    'mid_a': -.001, 'mid_b': .001, 'highlight_a': .012, 'highlight_b': .015,
                    'hue_shift_deg': 1.0},
}


def _pixel_sha(rgb: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(rgb)).cast('B')).hexdigest()


def _strength(value, name: str) -> float:
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError(f'{name} must be finite and between 0 and 1')
    return float(value)


def _validate_endpoint(array, name: str, shape):
    if not isinstance(array, np.ndarray):
        raise ValueError(f'{name} must be a NumPy uint8 RGB array')
    validate_rgb(array)
    if array.dtype != np.uint8 or array.shape != shape:
        raise ValueError(f'{name} must be uint8 RGB with the source dimensions')


def analyze_style(source_rgb: np.ndarray, preset: str, *,
                  technical_base: np.ndarray | None = None,
                  technical_version: str | None = None) -> dict:
    """Create a JSON-safe plan tied to source and optional technical endpoint identities."""
    validate_rgb(source_rgb)
    if source_rgb.dtype != np.uint8:
        raise ValueError('source_rgb must be uint8 RGB')
    if preset not in PRESETS:
        raise ValueError(f'preset must be one of {PRESETS}')
    technical = None
    if technical_base is not None:
        _validate_endpoint(technical_base, 'technical_base', source_rgb.shape)
        if not isinstance(technical_version, str) or not technical_version.strip():
            raise ValueError('technical_version is required with technical_base')
        technical = {'sha256': _pixel_sha(technical_base),
                     'version': technical_version, 'size': [int(source_rgb.shape[1]), int(source_rgb.shape[0])]}
    elif technical_version is not None:
        raise ValueError('technical_version requires technical_base')
    curve_x, curve_y = _CURVES[preset]
    plan = {
        'version': VERSION,
        'preset': preset,
        'source': {'sha256': _pixel_sha(source_rgb),
                   'size': [int(source_rgb.shape[1]), int(source_rgb.shape[0])]},
        'technical_base': technical,
        'curve': {'x': list(curve_x), 'y': list(curve_y), 'interpolation': 'piecewise-linear'},
        'palette': dict(_PALETTE[preset]),
        'domain': 'native uint8 display-sRGB RGB; encoded-luma curve and OKLab palette offsets',
        'intent': ('Explicit user-selected creative look; no automatic night/sunset scene gate. '
                   'Skin-like protection is a color-only heuristic, not face detection.'),
        'processing': {'row_chunk': ROW_CHUNK, 'endpoint_policy': 'preserve source black pixels and prevent new 255 channel values'},
    }
    json.dumps(plan, allow_nan=False)
    return plan


def _smoothstep(edge0, edge1, value):
    t = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _srgb_to_linear(rgb):
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def _linear_to_srgb(rgb):
    return np.where(rgb <= .0031308, rgb * 12.92, 1.055 * np.maximum(rgb, 0.0) ** (1 / 2.4) - .055)


def _linear_rgb_to_oklab(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    l = np.cbrt(.4122214708*r + .5363325363*g + .0514459929*b)
    m = np.cbrt(.2119034982*r + .6806995451*g + .1073969566*b)
    s = np.cbrt(.0883024619*r + .2817188376*g + .6299787005*b)
    L = .2104542553*l + .7936177850*m - .0040720468*s
    a = 1.9779984951*l - 2.4285922050*m + .4505937099*s
    bb = .0259040371*l + .7827717662*m - .8086757660*s
    return L, a, bb


def _oklab_to_linear_rgb(L, a, b):
    l_ = L + .3963377774*a + .2158037573*b
    m_ = L - .1055613458*a - .0638541728*b
    s_ = L - .0894841775*a - 1.2914855480*b
    l, m, s = l_**3, m_**3, s_**3
    r = 4.0767416621*l - 3.3077115913*m + .2309699292*s
    g = -1.2684380046*l + 2.6097574011*m - .3413193965*s
    blue = -.0041960863*l - .7034186147*m + 1.7076147010*s
    return np.stack((r, g, blue), axis=-1)


def _check_plan(source_rgb, plan, technical_base, technical_version):
    if not isinstance(plan, dict) or plan.get('version') != VERSION:
        raise ValueError('Unsupported film-style plan version')
    if plan.get('preset') not in PRESETS:
        raise ValueError('Unsupported film-style preset')
    source = plan.get('source')
    if (not isinstance(source, dict) or source.get('sha256') != _pixel_sha(source_rgb)
            or source.get('size') != [int(source_rgb.shape[1]), int(source_rgb.shape[0])]):
        raise ValueError('Plan source hash/size does not match input')
    expected = plan.get('technical_base')
    if expected is None:
        if technical_base is not None or technical_version is not None:
            raise ValueError('Plan was created without a technical endpoint')
    else:
        if technical_base is None:
            raise ValueError('Plan requires its bound technical endpoint')
        _validate_endpoint(technical_base, 'technical_base', source_rgb.shape)
        if (not isinstance(technical_version, str) or not technical_version.strip()
                or expected.get('version') != technical_version
                or expected.get('sha256') != _pixel_sha(technical_base)
                or expected.get('size') != [int(source_rgb.shape[1]), int(source_rgb.shape[0])]):
            raise ValueError('Plan technical endpoint hash/version/size does not match')
    curve = plan.get('curve')
    if not isinstance(curve, dict) or curve.get('interpolation') != 'piecewise-linear':
        raise ValueError('Malformed film-style curve')
    x, y = np.asarray(curve.get('x'), dtype=np.float64), np.asarray(curve.get('y'), dtype=np.float64)
    if (x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 2
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or x[0] != 0 or x[-1] != 1 or y[0] != 0 or y[-1] != 1
            or (np.diff(x) <= 0).any() or (np.diff(y) < 0).any()
            or (x < 0).any() or (x > 1).any() or (y < 0).any() or (y > 1).any()):
        raise ValueError('Film-style curve must be finite, bounded, and monotone with fixed endpoints')
    if plan.get('palette') != _PALETTE[plan['preset']]:
        raise ValueError('Film-style palette does not match the selected preset')
    return x, y


def _render(base: np.ndarray, plan: dict, x, curve_y):
    preset = plan['preset']
    palette = plan['palette']
    output = np.empty_like(base)
    counters = {'low_chroma_pixels': 0, 'skin_color_heuristic_pixels': 0,
                'attempted_new_full_channel_values': 0, 'restored_new_full_channel_values': 0,
                'attempted_new_black_pixels': 0, 'restored_new_black_pixels': 0,
                'protected_exact_gray_pixels': 0}
    for row in range(0, base.shape[0], ROW_CHUNK):
        source = base[row:row + ROW_CHUNK]
        rgb = source.astype(np.float32) / 255.0
        y = rgb @ LUMA
        mapped_y = np.interp(y, x, curve_y).astype(np.float32)
        gain = mapped_y / np.maximum(y, 1e-7)
        toned = np.clip(rgb * gain[..., None], 0, 1)

        linear = _srgb_to_linear(toned)
        L, a, b = _linear_rgb_to_oklab(linear)
        chroma = np.sqrt(a*a + b*b)
        hue = np.degrees(np.arctan2(b, a))
        is_low_chroma = chroma < .018
        skin_like = ((hue >= 22) & (hue <= 88) & (chroma >= .04) & (chroma <= .24)
                     & (y >= .18) & (y <= .88))
        skin_factor = np.where(skin_like, .35, 1.0)

        nonblack = _smoothstep(.004, .055, y)
        shadow = (1.0 - _smoothstep(.08, .43, y)) * nonblack
        highlight = _smoothstep(.57, .94, y)
        mid = _smoothstep(.10, .34, y) * (1.0 - _smoothstep(.72, .94, y))
        color_gate = (~is_low_chroma).astype(np.float32) * skin_factor
        a = a * (1.0 + palette['chroma'] * mid * color_gate)
        b = b * (1.0 + palette['chroma'] * mid * color_gate)
        da = (palette['shadow_a'] * shadow + palette['mid_a'] * mid
              + palette['highlight_a'] * highlight) * color_gate
        db = (palette['shadow_b'] * shadow + palette['mid_b'] * mid
              + palette['highlight_b'] * highlight) * color_gate
        angle = math.radians(palette['hue_shift_deg']) * mid * color_gate
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        a_rot = a * cos_a - b * sin_a + da
        b_rot = a * sin_a + b * cos_a + db
        adjusted_linear = _oklab_to_linear_rgb(L, a_rot, b_rot)
        encoded = _linear_to_srgb(adjusted_linear)
        encoded = np.clip(encoded, 0.0, 1.0)
        quantized = np.floor(encoded * 255.0 + .5).astype(np.uint8)

        # A fixed neutral curve may alter grayscale luminance, but never its hue.
        exact_gray = (source[..., 0] == source[..., 1]) & (source[..., 1] == source[..., 2])
        gray_value = np.floor(mapped_y * 255.0 + .5).clip(0, 255).astype(np.uint8)
        quantized[exact_gray] = gray_value[exact_gray, None]

        # Never create a new full-value channel. Restore only the offending channel,
        # preserving the rest of the styled pixel. Keep already-black source pixels black.
        attempted_full = (quantized == 255) & (source != 255)
        counters['attempted_new_full_channel_values'] += int(attempted_full.sum())
        quantized[attempted_full] = source[attempted_full]
        attempted_black = np.all(quantized == 0, axis=-1) & ~np.all(source == 0, axis=-1)
        counters['attempted_new_black_pixels'] += int(attempted_black.sum())
        quantized[attempted_black] = source[attempted_black]
        counters['low_chroma_pixels'] += int(is_low_chroma.sum())
        counters['skin_color_heuristic_pixels'] += int(skin_like.sum())
        counters['protected_exact_gray_pixels'] += int(exact_gray.sum())
        output[row:row + ROW_CHUNK] = quantized
    counters['restored_new_full_channel_values'] = counters['attempted_new_full_channel_values']
    counters['restored_new_black_pixels'] = counters['attempted_new_black_pixels']
    return output, counters


def compose(source_rgb: np.ndarray, plan: dict, *, technical_base: np.ndarray | None = None,
            technical_version: str | None = None, technical_strength: float = 0.0,
            style_strength: float = 0.0) -> tuple[dict, np.ndarray]:
    """Compose from the immutable source; strength changes never accumulate prior renders.

    With both strengths zero the output is exactly the source. With style strength zero,
    output is exactly the source-to-technical blend, if a versioned endpoint was supplied.
    """
    validate_rgb(source_rgb)
    if source_rgb.dtype != np.uint8:
        raise ValueError('source_rgb must be uint8 RGB')
    technical_strength = _strength(technical_strength, 'technical_strength')
    style_strength = _strength(style_strength, 'style_strength')
    curve_x, curve_y = _check_plan(source_rgb, plan, technical_base, technical_version)
    if technical_base is None and technical_strength != 0:
        raise ValueError('technical_strength requires a bound technical_base')
    if technical_base is None:
        base = source_rgb
    elif technical_strength == 0:
        base = source_rgb
    elif technical_strength == 1:
        base = technical_base
    else:
        base = np.empty_like(source_rgb)
        for row in range(0, source_rgb.shape[0], ROW_CHUNK):
            src = source_rgb[row:row + ROW_CHUNK].astype(np.float32)
            tech = technical_base[row:row + ROW_CHUNK].astype(np.float32)
            base[row:row + ROW_CHUNK] = np.floor(src + technical_strength * (tech - src) + .5).clip(0, 255).astype(np.uint8)
    if style_strength == 0:
        result = base.copy()
        counters = {'low_chroma_pixels': 0, 'skin_color_heuristic_pixels': 0,
                    'attempted_new_full_channel_values': 0, 'restored_new_full_channel_values': 0,
                    'attempted_new_black_pixels': 0, 'restored_new_black_pixels': 0,
                    'protected_exact_gray_pixels': 0}
    else:
        styled, counters = _render(base, plan, curve_x, curve_y)
        if style_strength == 1:
            result = styled
        else:
            result = np.empty_like(source_rgb)
            for row in range(0, source_rgb.shape[0], ROW_CHUNK):
                src = base[row:row + ROW_CHUNK].astype(np.float32)
                look = styled[row:row + ROW_CHUNK].astype(np.float32)
                result[row:row + ROW_CHUNK] = np.floor(src + style_strength * (look - src) + .5).clip(0, 255).astype(np.uint8)

    metadata = {
        'version': VERSION, 'preset': plan['preset'], 'plan_sha256': hashlib.sha256(
            json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
        'source_sha256': _pixel_sha(source_rgb), 'source_size': [int(source_rgb.shape[1]), int(source_rgb.shape[0])],
        'technical_base_sha256': plan['technical_base']['sha256'] if plan['technical_base'] else None,
        'technical_version': plan['technical_base']['version'] if plan['technical_base'] else None,
        'technical_strength': technical_strength, 'style_strength': style_strength,
        'base_sha256': _pixel_sha(base), 'output_sha256': _pixel_sha(result),
        'composition': 'source-to-technical blend, then selected look at style strength; both axes recomputed from source',
        'color_protection': {'low_chroma_pixels': counters['low_chroma_pixels'],
                             'skin_color_heuristic_pixels': counters['skin_color_heuristic_pixels'],
                             'skin_protection_semantics': 'color-gamut heuristic only; not face detection'},
        'endpoint_protection': {'attempted_new_full_channel_values': counters['attempted_new_full_channel_values'],
                                'restored_new_full_channel_values': counters['restored_new_full_channel_values'],
                                'attempted_new_black_pixels': counters['attempted_new_black_pixels'],
                                'restored_new_black_pixels': counters['restored_new_black_pixels']},
        'protected_exact_gray_pixels': counters['protected_exact_gray_pixels'],
        'identity': bool(np.array_equal(result, source_rgb)),
        'semantics': 'Film-inspired deterministic display-sRGB palette and tone look; not a named-film simulation, face mask, or scene-aware correction.',
    }
    return metadata, result

