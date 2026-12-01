import hashlib
import json

import numpy as np
from PIL import Image
import pytest

from src import color_lighting_candidate as candidate
from src import white_balance
from src.scene_policy import LIGHTING, SUBJECTS


def _scene(light='daylight', subject='people'):
    view = {
        'lighting': {key: .1 if key == light else 0. for key in LIGHTING},
        'subject': {key: .1 if key == subject else 0. for key in SUBJECTS},
    }
    return {'status': 'available', 'views': {'full_frame': view, 'center_crop': view}}


def _photo():
    # Avoid endpoints and include low, middle, and highlight values for numeric controls.
    rng = np.random.default_rng(43)
    return rng.integers(8, 76, (64, 80, 3), dtype=np.uint8)


def _base_from_stub(monkeypatch):
    calls = {'count': 0}

    def wb_stub(rgb, scene, policy):
        calls['count'] += 1
        base = rgb.copy()
        # Small, deterministic bounded warm-cast correction; no accumulated edits.
        base[..., 0] = np.maximum(base[..., 0].astype(np.int16) - 2, 0).astype(np.uint8)
        base[..., 2] = np.minimum(base[..., 2].astype(np.int16) + 2, 255).astype(np.uint8)
        return {'version': 'bounded-deepwb-v2', 'status': 'applied', 'applied': True,
                'reason': 'stub_supported_cast', 'output_pixels_sha256': hashlib.sha256(base.tobytes()).hexdigest()}, base

    monkeypatch.setattr(candidate, 'analyze_scene', lambda _: _scene())
    monkeypatch.setattr(candidate, 'correct_white_balance', wb_stub)
    return calls


def test_source_only_analysis_and_independent_strengths(monkeypatch):
    calls = _base_from_stub(monkeypatch)
    source = _photo()
    before = source.copy()
    metadata, base, adjusted = candidate.correct(source)
    plan = metadata['tone_plan']
    assert calls['count'] == 1
    assert plan['source']['sha256'] == hashlib.sha256(source.tobytes()).hexdigest()

    # Recomposition uses the same cached base/plan and does not invoke WB again.
    no_change_meta, no_change = candidate.recompose(source, base, plan, 0., 0.)
    np.testing.assert_array_equal(no_change, source)
    color_only_meta, color_only = candidate.recompose(source, base, plan, 1., 0.)
    tone_only_meta, tone_only = candidate.recompose(source, base, plan, 0., 1.)
    combined_meta, combined = candidate.recompose(source, base, plan, 1., 1.)
    assert calls['count'] == 1
    assert not np.array_equal(color_only, source)
    assert not np.array_equal(tone_only, source)
    assert not np.array_equal(combined, color_only)
    assert not np.array_equal(combined, tone_only)
    np.testing.assert_array_equal(source, before)
    assert adjusted.dtype == np.uint8
    assert no_change_meta['tone']['identity']
    assert color_only_meta['lighting_strength'] == 0.
    assert tone_only_meta['color_strength'] == 0.
    assert combined_meta['source_relative_guards']['new_black_after_restore'] == 0
    assert combined_meta['source_relative_guards']['new_full_after_restore'] == 0


def test_bounded_wbv2_integration_uses_cpu_model_stub(monkeypatch):
    class ModelStub:
        def run(self, _, feed):
            sample = feed['image']
            y = (sample[:, 0:1] * .2126 + sample[:, 1:2] * .7152
                 + sample[:, 2:3] * .0722)
            # Simulated conservative neutral improvement, with no external model load.
            return [np.clip(y + .45 * (sample - y), 0, 1)]

    monkeypatch.setattr(candidate, 'analyze_scene', lambda _: _scene())
    monkeypatch.setattr(white_balance, 'load_wb_model', lambda: ModelStub())
    rng = np.random.default_rng(91)
    source = rng.integers(30, 190, (96, 128, 3), dtype=np.int16)
    source[..., 0] = np.clip(source[..., 0] + 18, 0, 255)
    source[..., 2] = np.clip(source[..., 2] - 12, 0, 255)
    source = source.astype(np.uint8)
    metadata, base, adjusted = candidate.correct(source)
    wb_meta = metadata['white_balance']
    assert wb_meta['version'] == 'bounded-deepwb-v2'
    assert wb_meta['applied']
    assert wb_meta['mode'] in ('full_chroma', 'tint_only')
    assert base.dtype == adjusted.dtype == np.uint8
    assert not np.shares_memory(base, source)
    assert np.all(np.abs(base.astype(np.int16) - source.astype(np.int16)) <= 10)


def test_processing_failure_returns_recomposable_identity_plan(monkeypatch):
    source = _photo()
    monkeypatch.setattr(candidate, 'scene_limits',
                        lambda *_: (_ for _ in ()).throw(RuntimeError('stub failure')))
    metadata, base, output = candidate.correct(source, evidence={'status': 'available'})
    assert metadata['status'] == 'fallback'
    assert metadata['white_balance']['applied'] is False
    assert metadata['tone_plan'] is not None
    _, lighting_only = candidate.recompose(source, base, metadata['tone_plan'], 0., 1.)
    _, all_off = candidate.recompose(source, base, metadata['tone_plan'], 0., 0.)
    np.testing.assert_array_equal(output, source)
    np.testing.assert_array_equal(lighting_only, source)
    np.testing.assert_array_equal(all_off, source)


def test_tone_plan_rejects_another_source():
    source = _photo()
    metadata, base, _ = candidate.correct(source, evidence={'status': 'unavailable'})
    wrong = source.copy()
    wrong[0, 0, 0] ^= 1
    with pytest.raises(ValueError, match='source|Source|hash'):
        candidate.recompose(wrong, base, metadata['tone_plan'], 0., 1.)


def test_near_gray_skips_wb_exactly(monkeypatch):
    monkeypatch.setattr(candidate, 'analyze_scene', lambda _: _scene())
    monkeypatch.setattr(candidate, 'correct_white_balance', lambda *args: pytest.fail('gray should skip WB'))
    gray = np.repeat(_photo()[..., :1], 3, axis=-1)
    metadata, base, _ = candidate.correct(gray)
    np.testing.assert_array_equal(base, gray)
    assert metadata['white_balance']['reason'] == 'near_gray_source'


@pytest.mark.parametrize('value,name', [(-.1, 'color_strength'), (1.1, 'lighting_strength'),
                                         (float('nan'), 'color_strength')])
def test_strength_validation(value, name):
    source = _photo()
    metadata, base, _ = candidate.correct(source, evidence={'status': 'unavailable'})
    args = {'color_strength': 1., 'lighting_strength': 1.}
    args[name] = value
    with pytest.raises(ValueError, match='strength|Strength'):
        candidate.recompose(source, base, metadata['tone_plan'], **args)


def test_process_photo_records_input_icc_size_hash_and_arrays(monkeypatch, tmp_path):
    monkeypatch.setattr(candidate, 'analyze_scene', lambda _: {'status': 'unavailable'})
    source = _photo()
    path = tmp_path / 'source.png'
    Image.fromarray(source).save(path)
    metadata, arrays = candidate.process_photo(path)
    assert metadata['input_status'] == 'experimental_color_lighting'
    assert metadata['processing_version'] == candidate.VERSION
    assert metadata['selected_recipe'] == candidate.VERSION
    assert metadata['input_size'] == [80, 64]
    assert metadata['input_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert metadata['icc']['embedded_icc_converted_to_srgb'] is False
    assert metadata['original_sha256'] == hashlib.sha256(arrays['original'].tobytes()).hexdigest()
    assert metadata['quality_status'].startswith('experimental')
    assert set(arrays) == {'original', 'color_base', 'adjusted'}
    json.dumps(metadata, allow_nan=False)
