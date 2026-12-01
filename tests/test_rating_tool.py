"""Blind rating bundle builder and analysis: side balance, blindness, key mapping and decision rule."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'frontend/rating' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = load('build_rating_bundle')
analyze = load('analyze_ratings')


def make_pairs(folder, count=5):
    items = []
    for i in range(count):
        a = np.full((40, 60, 3), 60 + i, np.uint8)
        b = a.copy()
        b[..., 0] += 80  # version B is clearly redder, so sides can be checked from pixels
        Image.fromarray(a).save(folder / f'{i}-a.png')
        Image.fromarray(b).save(folder / f'{i}-b.png')
        items.append({'source': f'photo-{i}', 'label': 'night', 'A': f'{i}-a.png', 'B': f'{i}-b.png'})
    pairs = {'name': 'test', 'title': '试评', 'baseline': 'A', 'candidate': 'B',
             'versions': {'A': 'baseline-version', 'B': 'candidate-version'}, 'items': items}
    path = folder / 'pairs.json'
    path.write_text(json.dumps(pairs))
    return path


def ratings_for(key, pick):
    return {'bundle_id': key['bundle_id'], 'spec_sha256': key['spec_sha256'], 'ratings': [
        {'item_id': item['item_id'], 'left': item['preview_files']['left'], 'right': item['preview_files']['right'],
         'choice': pick(item), 'severe_left': False, 'severe_right': False}
        for item in key['items']]}


def test_bundle_is_balanced_deterministic_blind_and_mapped(tmp_path):
    pairs = make_pairs(tmp_path)
    _, key_one = build.build(pairs, tmp_path / 'one', seed=7, long_edge=32)
    _, key_two = build.build(pairs, tmp_path / 'two', seed=7, long_edge=32)
    one, two = json.loads(key_one.read_text()), json.loads(key_two.read_text())
    assert [i['left_version'] for i in one['items']] == [i['left_version'] for i in two['items']]
    assert sorted(i['left_version'] for i in one['items']) == ['A', 'A', 'A', 'B', 'B']
    spec_text = (tmp_path / 'one/spec.js').read_text()
    for secret in ('baseline-version', 'candidate-version', 'photo-', 'night', 'A.png', 'B.png'):
        assert secret not in spec_text
    for item in one['items']:
        with Image.open(tmp_path / 'one' / item['preview_files']['left']) as left, \
                Image.open(tmp_path / 'one' / item['preview_files']['right']) as right:
            assert left.size == right.size and max(left.size) == 32
            left_red = np.asarray(left)[..., 0].mean()
            right_red = np.asarray(right)[..., 0].mean()
        assert (left_red > right_red) == (item['left_version'] == 'B')
    with pytest.raises(FileExistsError):
        build.build(pairs, tmp_path / 'one', seed=7, long_edge=32)


def test_analysis_maps_sides_to_versions_and_applies_rule(tmp_path):
    _, key_path = build.build(make_pairs(tmp_path), tmp_path / 'bundle', seed=3, long_edge=32)
    key = json.loads(key_path.read_text())
    always_candidate = ratings_for(key, lambda item: 'left' if item['left_version'] == 'B' else 'right')
    summary = analyze.analyze(key, always_candidate, min_items=5)
    assert summary['counts']['candidate_wins'] == 5 and summary['counts']['baseline_wins'] == 0
    assert summary['p_value_one_sided'] == pytest.approx(1 / 32)
    assert summary['decision'] == 'promote'
    assert analyze.analyze(key, always_candidate)['decision'] == 'not_a_formal_test'

    for rating in always_candidate['ratings'][:3]:
        item = next(i for i in key['items'] if i['item_id'] == rating['item_id'])
        rating['severe_left' if item['left_version'] == 'B' else 'severe_right'] = True
    flagged = analyze.analyze(key, always_candidate, min_items=5)
    assert flagged['counts']['candidate_clearly_worse'] == 3 and flagged['decision'] == 'keep_baseline'

    ties = analyze.analyze(key, ratings_for(key, lambda item: 'same'), min_items=5)
    assert ties['counts']['ties'] == 5 and ties['p_value_one_sided'] == 1.0 and ties['decision'] == 'keep_baseline'

    tampered = ratings_for(key, lambda item: 'left')
    tampered['ratings'][0]['left'], tampered['ratings'][0]['right'] = (tampered['ratings'][0]['right'],
                                                                       tampered['ratings'][0]['left'])
    with pytest.raises(ValueError):
        analyze.analyze(key, tampered, min_items=5)


def test_binomial_tail_matches_plan_threshold():
    assert analyze.binomial_tail(20, 30) == pytest.approx(0.0493685734)
    assert analyze.binomial_tail(19, 30) > 0.05
    assert analyze.binomial_tail(0, 0) == 1.0
