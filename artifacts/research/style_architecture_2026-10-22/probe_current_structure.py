"""Small synthetic structural checks; no photo/model inference or production edits.

Run from the project root: venv/bin/python -m
artifacts.research.style_architecture_2026-10-22.probe_current_structure
or use runpy with the root on sys.path. Writes only its research receipt.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from src.film_style import PRESETS, VERSION, analyze_style, compose, _smoothstep
from src.lut_natural import protect_rgb


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = Path(__file__).with_name('structural_probe.json')
FILES = ('src/film_style.py', 'src/lut_natural.py', 'src/photo_input.py',
         'src/photo_delivery.py', 'src/global_tone.py', 'app/streamlit_app.py')


def hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES}


def run():
    before = hashes()
    rng = np.random.default_rng(20261022)
    source = rng.integers(10, 220, (24, 32, 3), dtype=np.uint8)
    source[1, 1] = source[20, 28] = [100, 120, 150]
    technical = (source.astype(np.int16) + [20, -5, 3]).astype(np.uint8)
    base = np.floor(source.astype(np.float32) + .5 * (
        technical.astype(np.float32) - source.astype(np.float32)) + .5).astype(np.uint8)
    permutation = rng.permutation(source.shape[0] * source.shape[1])
    inverse = np.argsort(permutation)
    shuffled = source.reshape(-1, 3)[permutation].reshape(source.shape)
    records = []
    for preset in PRESETS:
        plan = analyze_style(source, preset, technical_base=technical,
                             technical_version='synthetic-additive-endpoint-v1')
        meta, output = compose(source, plan, technical_base=technical,
                               technical_version='synthetic-additive-endpoint-v1',
                               technical_strength=.5, style_strength=1)
        _, explicit = compose(base, analyze_style(base, preset), style_strength=1)
        _, original_style = compose(source, analyze_style(source, preset), style_strength=1)
        _, permuted_style = compose(shuffled, analyze_style(shuffled, preset), style_strength=1)
        unshuffled = permuted_style.reshape(-1, 3)[inverse].reshape(source.shape)
        zero_meta, zero = compose(source, plan, technical_base=technical,
                                 technical_version='synthetic-additive-endpoint-v1',
                                 technical_strength=0, style_strength=0)
        record = {
            'preset': preset,
            'sequential_composition_exact': bool(np.array_equal(output, explicit)),
            'technical_stage_changes_styled_pixels': int(np.any(output != original_style, axis=-1).sum()),
            'position_permutation_equivariance_exact': bool(np.array_equal(unshuffled, original_style)),
            'same_color_different_neighborhood_outputs_equal': bool(np.array_equal(
                original_style[1, 1], original_style[20, 28])),
            'both_zero_exact_source': bool(np.array_equal(zero, source)),
            'composition_metadata': meta['composition'],
        }
        assert record['sequential_composition_exact']
        assert record['position_permutation_equivariance_exact']
        assert record['both_zero_exact_source'] and zero_meta['identity']
        records.append(record)
    brighter_endpoint = source + np.uint8(10)
    natural_meta, protected = protect_rgb(source, brighter_endpoint,
                                         caps={'color_strength': .35, 'tone_lift': 0.0})
    receipt = {
        'scope': 'synthetic structural diagnostics only; not photograph quality or user preference',
        'film_version': VERSION,
        'shape_hwc': list(source.shape), 'seed': 20261022,
        'sources_before': before,
        'film_checks': records,
        'natural_chroma_only_probe': {
            'input_endpoint': 'all channels +10 without clipping; synthetic only',
            'tone_lift_cap': 0,
            'endpoint_changed_positions': int(np.any(brighter_endpoint != source, axis=-1).sum()),
            'protected_changed_positions': int(np.any(protected != source, axis=-1).sum()),
            'maximum_output_delta_codes': int(np.abs(protected.astype(np.int16) - source).max()),
            'actual_tone_lift': natural_meta['settings']['tone_lift'],
        },
        'selective_palette_luma_gate': {
            'encoded_y': [.44, .55, .66, .8],
            'weight': (1 - _smoothstep(.44, .66, np.array([.44, .55, .66, .8]))).tolist(),
            'meaning': 'selective hue/chroma moves fade to zero above encoded y=.66; other tone/tint operations remain',
        },
        'sources_after': hashes(),
    }
    assert receipt['sources_before'] == receipt['sources_after']
    OUTPUT.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({
        'receipt': str(OUTPUT), 'source_files_unchanged': True,
        'film_checks': records,
        'natural_probe': receipt['natural_chroma_only_probe'],
    }, indent=2))


if __name__ == '__main__':
    run()
