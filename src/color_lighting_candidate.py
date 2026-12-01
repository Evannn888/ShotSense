"""Experimental source-only bounded color and global-lighting candidate.

This module is opt-in. It leaves the current photo pipeline and its defaults alone.
Recomposition blends the cached bounded-WB endpoint from the source, then applies
one fixed tone plan analyzed on the original source to that color-strength blend.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from src.adaptive_lut import validate_rgb
from src.scene_policy import analyze_scene, scene_limits
from src.white_balance import correct_white_balance
from src.global_tone import analyze_tone, apply_tone

VERSION = 'color-lighting-candidate-v1'
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _sha(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(contiguous).cast('B')).hexdigest()


def _strength(value, name):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError(f'{name} must be finite and between 0 and 1')
    return float(value)


def _near_gray(rgb):
    # Match the conservative channel-spread gate used by the existing WB candidate.
    sample = rgb[::max(1, (rgb.shape[0] + 255) // 256),
                 ::max(1, (rgb.shape[1] + 255) // 256)].astype(np.float32) / 255.0
    return float(np.percentile(np.ptp(sample, axis=-1), 95)) < 2 / 255


def _finalize(original, color_base, tone_plan, color_strength, lighting_strength):
    color_strength = _strength(color_strength, 'color_strength')
    lighting_strength = _strength(lighting_strength, 'lighting_strength')
    # The curve is analyzed on original once. The tone module verifies that
    # exact analysis source while safely applying the same plan to this
    # strength-specific color blend.
    color_working = np.empty_like(original)
    for row in range(0, original.shape[0], 128):
        source_chunk = original[row:row + 128]
        base_chunk = color_base[row:row + 128]
        blended = source_chunk.astype(np.float32) + color_strength * (
            base_chunk.astype(np.float32) - source_chunk.astype(np.float32))
        color_working[row:row + 128] = np.clip(np.floor(blended + 0.5), 0, 255).astype(np.uint8)
    tone_meta, toned = apply_tone(color_working, tone_plan, lighting_strength,
                                  source_rgb=original)
    if color_strength == 0 and lighting_strength == 0:
        output = original.copy()
        composition = 'exact source identity; neither adjustment is applied'
    else:
        output = toned
        composition = ('cached bounded-WB endpoint blended from original at color_strength, '
                       'then the fixed source-analyzed tone curve applied at lighting_strength')

    new_black_count = new_full_count = post_black = post_full = 0
    for row in range(0, original.shape[0], 128):
        source_chunk = original[row:row + 128]
        output_chunk = output[row:row + 128]
        new_black = np.all(output_chunk == 0, axis=-1) & ~np.all(source_chunk == 0, axis=-1)
        new_full = np.any(output_chunk == 255, axis=-1) & ~np.any(source_chunk == 255, axis=-1)
        new_black_count += int(new_black.sum())
        new_full_count += int(new_full.sum())
        bad = new_black | new_full
        output_chunk[bad] = source_chunk[bad]
        post_black += int((np.all(output_chunk == 0, axis=-1) & ~np.all(source_chunk == 0, axis=-1)).sum())
        post_full += int((np.any(output_chunk == 255, axis=-1) & ~np.any(source_chunk == 255, axis=-1)).sum())
    guarded_count = new_black_count + new_full_count
    metadata = {
        'version': VERSION,
        'color_strength': color_strength,
        'lighting_strength': lighting_strength,
        'tone': tone_meta,
        'composition': composition,
        'source_sha256': _sha(original),
        'color_base_sha256': _sha(color_base),
        'output_sha256': _sha(output),
        'source_relative_guards': {
            'new_black_before_restore': new_black_count,
            'new_full_before_restore': new_full_count,
            'restored_positions': guarded_count,
            'new_black_after_restore': post_black,
            'new_full_after_restore': post_full,
        },
        'quality_status': 'experimental; frozen photographic comparison and aesthetic acceptance pending',
        'semantics': ('Source-only bounded learned display-sRGB WB and source-bound '
                      'global encoded-luma tone adjustments with separate strengths; no LUT chain, '
                      'no sharpening or detail generation.'),
    }
    return metadata, output


def correct(rgb, evidence=None):
    """Analyze source once and return ``(metadata, color_base, adjusted)``."""
    validate_rgb(rgb)
    original = np.ascontiguousarray(rgb).copy()
    started = time.perf_counter()
    try:
        scene = analyze_scene(original) if evidence is None else evidence
        policy = scene_limits(original, scene)
        wb_meta = {'version': 'bounded-deepwb-v2', 'status': 'skipped',
                   'applied': False, 'reason': 'near_gray_source'}
        color_base = original.copy()
        if not _near_gray(original):
            wb_meta, candidate = correct_white_balance(original, scene, policy)
            if wb_meta.get('applied'):
                color_base = candidate.copy()
        # Reuse the existing source scene evidence for intent protection. The
        # tone analyzer interprets the two source views conservatively.
        tone_plan = analyze_tone(original, scene)
        final_meta, adjusted = _finalize(original, color_base, tone_plan, 1., 1.)
        metadata = {
            **final_meta,
            'processing_version': VERSION,
            'selected_recipe': VERSION,
            'input_status': 'experimental_color_lighting',
            'scene_analysis': scene,
            'scene_policy': policy,
            'white_balance': wb_meta,
            'tone_plan': tone_plan,
            'processing_seconds': time.perf_counter() - started,
        }
        return metadata, color_base, adjusted
    except Exception as error:
        # Safe source-preserving failure; metadata records why no candidate was made.
        try:
            tone_plan = analyze_tone(original, {'status': 'unavailable'})
        except Exception:
            tone_plan = None
        return {
            'version': VERSION,
            'processing_version': VERSION,
            'selected_recipe': VERSION,
            'input_status': 'experimental_color_lighting',
            'status': 'fallback',
            'error': type(error).__name__ + ': ' + str(error)[:200],
            'source_sha256': _sha(original),
            'color_base_sha256': _sha(original),
            'output_sha256': _sha(original),
            'white_balance': {'version': 'bounded-deepwb-v2', 'status': 'skipped',
                              'applied': False, 'reason': 'candidate_fallback'},
            'tone_plan': tone_plan,
            'quality_status': 'experimental; processing fallback to exact source',
            'source_relative_guards': {'new_black_after_restore': 0,
                                       'new_full_after_restore': 0},
            'processing_seconds': time.perf_counter() - started,
        }, original.copy(), original.copy()


def recompose(original, color_base, tone_plan, color_strength=1., lighting_strength=1.):
    """Recompose any strengths from source and cached color endpoint/plan."""
    validate_rgb(original)
    validate_rgb(color_base)
    if color_base.shape != original.shape:
        raise ValueError('color_base must have the same shape as original')
    return _finalize(np.ascontiguousarray(original), np.ascontiguousarray(color_base),
                     tone_plan, color_strength, lighting_strength)


def process_photo(path):
    """Decode one supported rendered photo and return metadata plus cached arrays."""
    from src.photo_input import decode_photo, FORMATS

    started = time.perf_counter()
    path = Path(path)
    original, profile = decode_photo(path)
    metadata, color_base, adjusted = correct(original)
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata.update({
        'schema_version': 1,
        'processing_version': VERSION,
        'input_status': 'experimental_color_lighting',
        'input_format': FORMATS[path.suffix.lower()],
        'input_sha256': file_hash,
        'input_size': [int(original.shape[1]), int(original.shape[0])],
        'output_size': [int(original.shape[1]), int(original.shape[0])],
        'icc': {'embedded_icc_converted_to_srgb': bool(profile),
                'without_icc': 'assumed sRGB'},
        'output_semantics': 'opaque 8-bit display-sRGB pixels; source-relative endpoint guard',
        'original_sha256': _sha(original),
        'color_base_sha256': _sha(color_base),
        'adjusted_sha256': _sha(adjusted),
        'selected_recipe': VERSION,
        'quality_status': metadata.get('quality_status',
            'experimental; frozen photographic comparison and aesthetic acceptance pending'),
        'timing': {'end_to_end_seconds': time.perf_counter() - started},
    })
    return metadata, {'original': original, 'color_base': color_base, 'adjusted': adjusted}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo', help='JPG, PNG or WebP input')
    parser.add_argument('--output', metavar='JSON', help='write metadata JSON to this path')
    parser.add_argument('--preview-source', metavar='NPZ',
                        help='write source, color_base, adjusted and cached plan to this NPZ')
    args = parser.parse_args(argv)
    metadata, images = process_photo(args.photo)
    payload = json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        Path(args.output).write_text(payload + '\n', encoding='utf-8')
    else:
        print(payload)
    if args.preview_source:
        Path(args.preview_source).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.preview_source,
                            original=images['original'], color_base=images['color_base'],
                            adjusted=images['adjusted'],
                            tone_plan_json=np.asarray(json.dumps(metadata.get('tone_plan'))))


if __name__ == '__main__':
    main()
