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

VERSION = 'film-style-v2'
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
    # Offsets are OKLab a/b creative controls, not named-film measurements.
    'warm_film': {'chroma': .14, 'shadow_a': -.004, 'shadow_b': -.010,
                  'mid_a': .008, 'mid_b': .030, 'highlight_a': .020, 'highlight_b': .044,
                  'hue_shift_deg': 1.0, 'green_center': 140.0,
                  'green_hue_shift_deg': -12.0, 'green_chroma': .20,
                  'blue_center': 260.0, 'blue_hue_shift_deg': 0.0, 'blue_chroma': -.24,
                  'skin_protection': .84},
    'clean_film': {'chroma': .17, 'shadow_a': -.010, 'shadow_b': -.030,
                   'mid_a': -.002, 'mid_b': -.016, 'highlight_a': .004, 'highlight_b': .009,
                   'hue_shift_deg': -1.0, 'green_center': 140.0,
                   'green_hue_shift_deg': 10.0, 'green_chroma': .18,
                   # OKLab hue is atan2(b, a): blue is near 250-265 degrees
                   # and cyan is near 190-220. Lower angles move these blues
                   # toward cyan; positive shifts move toward violet.
                   'blue_center': 235.0, 'blue_hue_shift_deg': -8.0, 'blue_chroma': .12,
                   'skin_protection': .78},
    'teal_orange': {'chroma': .18, 'shadow_a': -.032, 'shadow_b': -.029,
                    'mid_a': -.004, 'mid_b': -.002, 'highlight_a': .026, 'highlight_b': .044,
                    'hue_shift_deg': 1.0, 'green_center': 140.0,
                    'green_hue_shift_deg': 9.0, 'green_chroma': .10,
                    'blue_center': 235.0, 'blue_hue_shift_deg': -8.0, 'blue_chroma': .10,
                    'skin_protection': .84},
}


def _pixel_sha(rgb: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(rgb)).cast('B')).hexdigest()


def _strength(value, name: str) -> float:
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError(f'{name} must be finite and between 0 and 1')
    return float(value)


def _source_color_profile(source_rgb: np.ndarray) -> dict:
    """Classify near-monochrome input at the image level, never per pixel."""
    midtone_pixels = 0
    chroma_025 = 0
    chroma_060 = 0
    for row in range(0, source_rgb.shape[0], ROW_CHUNK):
        rgb = source_rgb[row:row + ROW_CHUNK].astype(np.float32) / 255.0
        L, a, b = _linear_rgb_to_oklab(_srgb_to_linear(rgb))
        chroma = np.sqrt(a * a + b * b)
        midtones = (L >= .04) & (L <= .96)
        midtone_pixels += int(np.count_nonzero(midtones))
        chroma_025 += int(np.count_nonzero(midtones & (chroma > .025)))
        chroma_060 += int(np.count_nonzero(midtones & (chroma > .060)))
    f025 = chroma_025 / max(1, midtone_pixels)
    f060 = chroma_060 / max(1, midtone_pixels)
    return {
        'classifier': 'source-global-oklab-midtone-v1',
        'midtone_pixel_count': int(midtone_pixels),
        'fraction_midtone_chroma_gt_0_025': round(float(f025), 8),
        'fraction_midtone_chroma_gt_0_060': round(float(f060), 8),
        'near_monochrome': bool(f025 <= .02 and f060 <= .005),
        'meaning': ('whole-image negative-control heuristic; if near monochrome, palette is suppressed for the whole image; '
                    'low-chroma pixels in color images remain eligible for bounded grading'),
    }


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
        if technical_version.startswith('film-style-'):
            raise ValueError('A prior film-style render cannot be used as a technical endpoint')
        technical = {'sha256': _pixel_sha(technical_base),
                     'version': technical_version, 'size': [int(source_rgb.shape[1]), int(source_rgb.shape[0])]}
    elif technical_version is not None:
        raise ValueError('technical_version requires technical_base')
    color_profile = _source_color_profile(source_rgb)
    curve_x, curve_y = _CURVES[preset]
    plan = {
        'version': VERSION,
        'preset': preset,
        'source': {'sha256': _pixel_sha(source_rgb),
                   'size': [int(source_rgb.shape[1]), int(source_rgb.shape[0])]},
        'technical_base': technical,
        'source_color_profile': color_profile,
        'curve': {'x': list(curve_x), 'y': list(curve_y), 'interpolation': 'piecewise-linear'},
        'palette': dict(_PALETTE[preset]),
        'domain': 'native uint8 display-sRGB RGB; encoded-luma curve and OKLab palette offsets',
        'intent': ('Explicit user-selected creative look; no automatic night/sunset scene gate. '
                   'Skin-like protection is a color-only heuristic, not face detection. '
                   'Whole-image near-monochrome protection allows restrained tint on low-chroma regions of color photographs.'),
        'processing': {'row_chunk': ROW_CHUNK, 'endpoint_policy': 'preserve source black pixels and pure-white pixels; preserve grayscale palette neutrality for a whole-image near-monochrome source; prevent new chromatic 255 values'},
    }
    json.dumps(plan, allow_nan=False)
    return plan


def _smoothstep(edge0, edge1, value):
    t = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hue_weight(hue, center, fade_start=14.0, fade_end=48.0):
    distance = np.abs((hue - center + 180.0) % 360.0 - 180.0)
    return 1.0 - _smoothstep(fade_start, fade_end, distance)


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
    expected_color_profile = _source_color_profile(source_rgb)
    if plan.get('source_color_profile') != expected_color_profile:
        raise ValueError('Plan source color profile does not match input')
    expected = plan.get('technical_base')
    if expected is None:
        if technical_base is not None or technical_version is not None:
            raise ValueError('Plan was created without a technical endpoint')
    else:
        if not isinstance(expected, dict):
            raise ValueError('Malformed technical endpoint identity')
        if technical_base is None:
            raise ValueError('Plan requires its bound technical endpoint')
        _validate_endpoint(technical_base, 'technical_base', source_rgb.shape)
        if (not isinstance(technical_version, str) or not technical_version.strip()
                or technical_version.startswith('film-style-')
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
    expected_x, expected_y = _CURVES[plan['preset']]
    if x.tolist() != expected_x or y.tolist() != expected_y:
        raise ValueError('Film-style curve does not match the selected preset')
    return x, y, expected_color_profile


def _render(base: np.ndarray, plan: dict, x, curve_y, source_color_profile):
    preset = plan['preset']
    palette = plan['palette']
    output = np.empty_like(base)
    counters = {'palette_tinted_low_chroma_pixels': 0, 'skin_color_heuristic_pixels': 0,
                'attempted_chromatic_255_values': 0, 'capped_chromatic_255_values': 0,
                'attempted_new_black_pixels': 0, 'restored_new_black_pixels': 0,
                'protected_exact_gray_pixels': 0}
    for row in range(0, base.shape[0], ROW_CHUNK):
        source = base[row:row + ROW_CHUNK]
        rgb = source.astype(np.float32) / 255.0
        y = rgb @ LUMA
        mapped_y = np.interp(y, x, curve_y).astype(np.float32)
        gain = mapped_y / np.maximum(y, 1e-7)
        toned_candidate = rgb * gain[..., None]
        tone_delta = toned_candidate - mapped_y[..., None]
        tone_ceiling = np.full_like(rgb, 254.0 / 255.0)
        tone_scale = np.ones_like(mapped_y)
        positive = tone_delta > 1e-9
        negative = tone_delta < -1e-9
        positive_room = (tone_ceiling - mapped_y[..., None]) / np.maximum(tone_delta, 1e-9)
        negative_room = mapped_y[..., None] / np.maximum(-tone_delta, 1e-9)
        tone_scale = np.minimum(tone_scale, np.min(np.where(positive, positive_room, 1.0), axis=-1))
        tone_scale = np.minimum(tone_scale, np.min(np.where(negative, negative_room, 1.0), axis=-1))
        tone_scale = np.clip(tone_scale, 0.0, 1.0)
        toned = mapped_y[..., None] + tone_scale[..., None] * tone_delta
        toned = np.maximum(toned, 0.0)

        linear = _srgb_to_linear(toned)
        L, a, b = _linear_rgb_to_oklab(linear)
        chroma = np.sqrt(a*a + b*b)
        hue = np.degrees(np.arctan2(b, a))
        # Smooth color-only skin-like gamut estimate (not a person/face mask).
        hue_distance = np.abs((hue - 52.0 + 180.0) % 360.0 - 180.0)
        skin_hue = 1.0 - _smoothstep(24.0, 48.0, hue_distance)
        skin_chroma = _smoothstep(.025, .060, chroma) * (1.0 - _smoothstep(.18, .29, chroma))
        skin_luma = _smoothstep(.12, .25, y) * (1.0 - _smoothstep(.82, .94, y))
        skin_protect = skin_hue * skin_chroma * skin_luma
        skin_factor = 1.0 - palette['skin_protection'] * skin_protect

        nonblack = _smoothstep(.004, .055, y)
        shadow = (1.0 - _smoothstep(.08, .43, y)) * nonblack
        highlight = _smoothstep(.57, .94, y)
        mid = _smoothstep(.10, .34, y) * (1.0 - _smoothstep(.72, .94, y))
        # Fade palette edits smoothly as source chroma approaches the sRGB
        # boundary. Highly saturated source colors have little gamut headroom;
        # continuing to rotate/add color there would force a large gamut-map
        # compression for a one-code input change. Tone shaping still applies.
        # Split additive split-tone tinting (kept restrained near neutrals and
        # saturated colors) from selective palette moves, which should still
        # reach common mid-chroma blues and greens.
        tint_headroom = 1.0 - _smoothstep(.04, .10, chroma)
        # Selective rotation/chroma needs real color information: fade it in
        # smoothly above near-neutrals (where OKLab hue is unstable), then
        # taper at the most saturated edge where gamut headroom vanishes.
        selective_chroma_gate = (_smoothstep(.025, .070, chroma)
                                 * (1.0 - _smoothstep(.14, .22, chroma)))
        palette_luma_gate = nonblack * (1.0 - _smoothstep(.88, .98, y))
        selective_luma_gate = 1.0 - _smoothstep(.44, .66, y)
        source_color_gate = 0.0 if source_color_profile['near_monochrome'] else 1.0
        base_gate = skin_factor * palette_luma_gate * source_color_gate
        tint_gate = base_gate * tint_headroom
        selective_gate = .82 * base_gate * selective_chroma_gate * selective_luma_gate
        green_weight = _hue_weight(hue, palette['green_center'])
        blue_weight = _hue_weight(hue, palette['blue_center'])
        chroma_scale = (1.0 + (palette['chroma'] * mid
                               + palette['green_chroma'] * green_weight
                               + palette['blue_chroma'] * blue_weight) * selective_gate)
        a = a * chroma_scale
        b = b * chroma_scale
        da = (palette['shadow_a'] * shadow + palette['mid_a'] * mid
              + palette['highlight_a'] * highlight) * tint_gate
        db = (palette['shadow_b'] * shadow + palette['mid_b'] * mid
              + palette['highlight_b'] * highlight) * tint_gate
        angle = np.radians(palette['hue_shift_deg'] * mid
                           + palette['green_hue_shift_deg'] * green_weight
                           + palette['blue_hue_shift_deg'] * blue_weight) * selective_gate
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        a_rot = a * cos_a - b * sin_a + da
        b_rot = a * sin_a + b * cos_a + db
        # Convert the OKLab palette target to linear sRGB, then compress it along
        # a neutral-anchored linear-RGB ray. The neutral anchor is computed at
        # the target OKLab L; the mapped point is in gamut, but this interpolation
        # does not claim to preserve exact OKLab lightness or hue.
        adjusted_linear = _oklab_to_linear_rgb(L, a_rot, b_rot)
        neutral_linear = _oklab_to_linear_rgb(L, np.zeros_like(L), np.zeros_like(L))
        # Gamut-map in linear sRGB around the neutral with the target OKLab L.
        # The uniform ceiling avoids a discontinuity when an input channel crosses 254/255.
        linear_ceiling = _srgb_to_linear(tone_ceiling)
        gamut_delta = adjusted_linear - neutral_linear
        gamut_scale = np.ones_like(L)
        gamut_positive = gamut_delta > 1e-9
        gamut_negative = gamut_delta < -1e-9
        upper_room = (linear_ceiling - neutral_linear) / np.maximum(gamut_delta, 1e-9)
        lower_room = neutral_linear / np.maximum(-gamut_delta, 1e-9)
        gamut_scale = np.minimum(gamut_scale, np.min(np.where(gamut_positive, upper_room, 1.0), axis=-1))
        gamut_scale = np.minimum(gamut_scale, np.min(np.where(gamut_negative, lower_room, 1.0), axis=-1))
        gamut_scale = np.clip(gamut_scale, 0.0, 1.0)
        gamut_linear = neutral_linear + gamut_scale[..., None] * gamut_delta
        encoded = np.minimum(np.maximum(_linear_to_srgb(gamut_linear), 0.0), tone_ceiling)
        quantized = np.floor(encoded * 255.0 + .5).astype(np.uint8)

        # A source-level near-monochrome decision keeps genuine grayscale and
        # near-monochrome photographs neutral as a whole. In a color image,
        # neutral walls/shadows may receive bounded creative palette separation.
        exact_gray = (source[..., 0] == source[..., 1]) & (source[..., 1] == source[..., 2])
        if source_color_profile['near_monochrome']:
            gray_value = np.floor(mapped_y * 255.0 + .5).clip(0, 255).astype(np.uint8)
            quantized[exact_gray] = gray_value[exact_gray, None]

        # The smooth gamut map reserves one code of headroom for any chromatic
        # output channel that reaches 255. Keep this source-independent so a
        # source channel at 255 cannot jump back from a compressed 254-edge value.
        # Preserve only the neutral white endpoint of an exact grayscale input.
        neutral_white_endpoint = exact_gray & np.all(source == 255, axis=-1)
        quantized[neutral_white_endpoint] = 255
        attempted_full = (quantized == 255) & ~neutral_white_endpoint[..., None]
        counters['attempted_chromatic_255_values'] += int(attempted_full.sum())
        quantized[attempted_full] = 254
        counters['capped_chromatic_255_values'] += int(attempted_full.sum())
        attempted_black = np.all(quantized == 0, axis=-1) & ~np.all(source == 0, axis=-1)
        counters['attempted_new_black_pixels'] += int(attempted_black.sum())
        quantized[attempted_black] = source[attempted_black]
        counters['palette_tinted_low_chroma_pixels'] += int(
            ((chroma < .03) & (tint_gate > .05)).sum())
        counters['skin_color_heuristic_pixels'] += int((skin_protect > .5).sum())
        if source_color_profile['near_monochrome']:
            counters['protected_exact_gray_pixels'] += int(exact_gray.sum())
        output[row:row + ROW_CHUNK] = quantized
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
    curve_x, curve_y, source_color_profile = _check_plan(
        source_rgb, plan, technical_base, technical_version)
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
        counters = {'palette_tinted_low_chroma_pixels': 0, 'skin_color_heuristic_pixels': 0,
                    'attempted_chromatic_255_values': 0, 'capped_chromatic_255_values': 0,
                    'attempted_new_black_pixels': 0, 'restored_new_black_pixels': 0,
                    'protected_exact_gray_pixels': 0}
    else:
        styled, counters = _render(base, plan, curve_x, curve_y, source_color_profile)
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
        'source_color_profile': source_color_profile,
        'color_protection': {'palette_tinted_low_chroma_pixels': counters['palette_tinted_low_chroma_pixels'],
                             'skin_color_heuristic_pixels': counters['skin_color_heuristic_pixels'],
                             'near_monochrome_policy': 'whole-image negative-control heuristic; low-chroma regions in color photos are eligible for palette grading',
                             'skin_protection_semantics': 'soft color heuristic only; not face detection'},
        'endpoint_protection': {'attempted_chromatic_255_values': counters['attempted_chromatic_255_values'],
                                'capped_chromatic_255_values': counters['capped_chromatic_255_values'],
                                'attempted_new_black_pixels': counters['attempted_new_black_pixels'],
                                'restored_new_black_pixels': counters['restored_new_black_pixels']},
        'protected_exact_gray_pixels': counters['protected_exact_gray_pixels'],
        'identity': bool(np.array_equal(result, source_rgb)),
        'semantics': 'Film-inspired deterministic display-sRGB palette and tone look; not a named-film simulation, face mask, or scene-aware correction.',
    }
    return metadata, result

