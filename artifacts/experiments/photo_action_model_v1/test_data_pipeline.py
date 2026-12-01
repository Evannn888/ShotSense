"""Synthetic-only contracts; no real source/target or scene inference access."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("photo_action_data_test_subject", HERE / "data_pipeline.py")
data = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = data
spec.loader.exec_module(data)


def source():
    yy, xx = np.mgrid[:24, :31]
    return np.stack((40 + xx * 3, 27 + yy * 4, 70 + xx + yy * 2), axis=-1).astype(np.uint8)


def scene(rgb):
    evidence = {"status": "available", "model_sha256": "model", "text_sha256": "text", "views": {}}
    for view in data.VIEWS:
        evidence["views"][view] = {
            "subject": {label: float(i) / 20 for i, label in enumerate(data.SUBJECTS)},
            "lighting": {label: float(i) / 20 for i, label in enumerate(data.LIGHTING)},
        }
    evidence["views"]["center_crop"]["subject"][data.SUBJECTS[0]] = .95
    return data.bind_scene(rgb, "file", evidence, model_sha256="model", text_sha256="text")


def test_features_have_exact_source_statistics_raw_cosines_and_disagreements():
    from src.jpeg_curve_candidate import source_features
    rgb = source()
    bound = scene(rgb)
    features = data.feature_vector(rgb, bound, "file")
    assert features.shape == (51,) and len(data.FEATURE_NAMES) == 51
    np.testing.assert_array_equal(features[:19], source_features(rgb))
    np.testing.assert_array_equal(features[19:27], np.arange(8, dtype=np.float32) / 20)
    assert features[-2:].tolist() == [1., 0.]
    assert features[19:49].max() < 1


@pytest.mark.parametrize("change", ("file", "pixel", "size", "model", "text"))
def test_features_reject_reused_cross_source_or_model_evidence(change):
    rgb = source()
    bound = scene(rgb)
    if change == "file":
        bound["source_file_sha256"] = "other"
    elif change == "pixel":
        rgb[0, 0, 0] += 1
    elif change == "size":
        bound["size"][0] += 1
    else:
        bound["evidence"][change + "_sha256"] = "other"
    with pytest.raises(ValueError):
        data.feature_vector(rgb, bound, "file")


def test_target_change_changes_cost_but_not_source_only_features():
    rgb = source()
    bound = scene(rgb)
    before = data.feature_vector(rgb, bound, "file")
    exact = data.low_frequency_cost(rgb, rgb.copy())
    changed = data.low_frequency_cost(rgb, np.zeros_like(rgb))
    after = data.feature_vector(rgb, bound, "file")
    assert exact["cost"] == 0 and changed["cost"] > 0
    np.testing.assert_array_equal(before, after)
    assert "target" not in data.feature_vector.__code__.co_varnames


def test_low_frequency_cost_fixed_weights_and_dimensions():
    black = np.zeros((40, 53, 3), dtype=np.uint8)
    white = np.full_like(black, 255)
    scores = data.low_frequency_cost(black, white)
    assert scores == {"cost": 1., "pooled32_rgb_l1": 1.,
                      "encoded_luma_quantile_l1": 1., "rgb_channel_mean_l1": 1.}
    with pytest.raises(ValueError, match="dimensions"):
        data.low_frequency_cost(black, white[:20])


def test_action_guards_never_modify_and_identity_is_always_legal():
    rgb = np.full((10, 100, 3), 80, dtype=np.uint8)
    assert data.action_legality(rgb, rgb)["legal"]
    output = rgb.copy()
    output[0, 0, 0] = 255
    before = output.copy()
    assert data.action_legality(rgb, output)["legal"]  # exactly0.001 is allowed
    output[0, 1, 1] = 255
    assert not data.action_legality(rgb, output)["legal"]
    output = rgb.copy()
    output[0, 0] = 0
    assert not data.action_legality(rgb, output)["legal"]
    output[0, 0] = 255
    assert not data.action_legality(rgb, output)["legal"]
    output = rgb.copy()
    output[0, 0, 0] = 0  # single-channel zero is recorded only indirectly, not all-black
    assert data.action_legality(rgb, output)["legal"]
    np.testing.assert_array_equal(rgb, np.full_like(rgb, 80))
    np.testing.assert_array_equal(before[0, 0], [255, 80, 80])


def test_verified_view_rejects_changed_bytes_high_depth_and_wrong_extension(tmp_path):
    path = tmp_path / "synthetic.png"
    rgb = source()
    Image.fromarray(rgb).save(path)
    digest = data.sha(path)
    np.testing.assert_array_equal(data.load_approved_view(path, digest), rgb)
    with pytest.raises(ValueError, match="SHA256"):
        data.load_approved_view(path, "0" * 64)
    wrong = tmp_path / "synthetic.tif"
    wrong.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="PNG views"):
        data.load_approved_view(wrong, digest)
    deep = tmp_path / "deep.png"
    Image.fromarray(np.zeros((20, 20), dtype=np.uint16)).save(deep)
    with pytest.raises(ValueError, match="8-bit RGB"):
        data.load_approved_view(deep, data.sha(deep))


def test_action_mapping_matches_frontend_and_reuses_exact_existing_recipes(monkeypatch):
    frontend = data.load_module("photo_action_frontend_map", data.ROOT / "frontend/build_data.py")
    assert tuple(frontend.ROUTES) == data.ACTION_IDS
    from src import scene_policy
    def no_real_scene(*args, **kwargs):
        raise AssertionError("Synthetic recipe test must not infer real scene model")
    monkeypatch.setattr(scene_policy, "load_scene_model", no_real_scene)
    rgb = source()
    original = rgb.copy()
    dependencies = data.renderer_dependencies()
    actions, baseline, meta = data.render_actions(rgb, scene(rgb)["evidence"], dependencies)
    technical, manual, lut, tables = dependencies
    _, expected_balanced = technical.apply_technical(rgb, technical.analyze_technical(rgb, mode="balanced"))
    _, expected_strong = manual.apply_manual(rgb, manual.analyze_manual(rgb))
    np.testing.assert_array_equal(actions[0], original)
    np.testing.assert_array_equal(actions[1], expected_balanced)
    np.testing.assert_array_equal(actions[5], expected_strong)
    np.testing.assert_array_equal(actions[2], lut.apply_hald_uint8(expected_balanced, tables["kodak_portra_400"], amount=.7))
    np.testing.assert_array_equal(actions[7], lut.apply_hald_uint8(expected_strong, tables["fuji_400h"], amount=.7))
    assert actions.shape == (9,) + rgb.shape and baseline.shape == rgb.shape
    assert meta["rule_plan"]["mode"] == "auto"
    np.testing.assert_array_equal(rgb, original)


def test_preparation_decodes_target_only_after_features_and_actions_and_never_caches_it(tmp_path, monkeypatch):
    """Exercise actual orchestration on one synthetic pair with a fake recognizer."""
    from src import scene_policy
    real_loader = data.load_approved_view
    real_features = data.feature_vector
    rgb = source()
    target = np.clip(rgb.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    for name, pixels in (("source", rgb), ("target", target)):
        Image.fromarray(pixels).save(tmp_path / (name + ".png"))
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "src/scene_policy.py").write_text("synthetic scene implementation identity")
    manifest_path = experiment / "source_manifest.json"
    manifest = {"photos": [{"source_id": "synthetic.dng", "group": "synthetic-group", "split": "train",
                            "source_view_path": "source.png", "source_view_sha256": data.sha(tmp_path / "source.png"),
                            "target_view_path": "target.png", "target_view_sha256": data.sha(tmp_path / "target.png")} ]}
    manifest_path.write_text(json.dumps(manifest))
    (experiment / "data_freeze.json").write_text("synthetic fixture only")
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "HERE", experiment)
    monkeypatch.setattr(data, "verify_freeze", lambda: {"source_manifest_path": "experiment/source_manifest.json",
                                                       "source_manifest_sha256": data.sha(manifest_path),
                                                       "approved_view_bytes": {"source.png": data.sha(tmp_path / "source.png"),
                                                                               "target.png": data.sha(tmp_path / "target.png")}})
    order = []
    def loader(path, expected):
        order.append("decode_" + Path(path).stem)
        return real_loader(path, expected, root=tmp_path)
    def recognize(pixels):
        order.append("scene")
        np.testing.assert_array_equal(pixels, rgb)
        evidence = scene(pixels)["evidence"]
        evidence["model_sha256"] = scene_policy.MODEL_SHA
        evidence["text_sha256"] = scene_policy.TEXT_SHA
        return evidence
    def features(*args):
        order.append("features")
        return real_features(*args)
    def render(pixels, evidence, dependencies):
        order.append("actions")
        return np.stack([pixels.copy() for _ in range(9)]), pixels.copy(), {"synthetic": True}
    monkeypatch.setattr(data, "load_approved_view", loader)
    monkeypatch.setattr(data, "feature_vector", features)
    monkeypatch.setattr(scene_policy, "analyze_scene", recognize)
    monkeypatch.setattr(data, "render_actions", render)
    monkeypatch.setattr(data, "renderer_dependencies", lambda: ())
    receipt = data.prepare(manifest_path)
    assert order == ["decode_source", "scene", "features", "actions", "decode_target"]
    assert receipt["count"] == 1
    with np.load(experiment / "prepared/dataset.npz", allow_pickle=False) as dataset:
        assert dataset["features"].shape == (1, 51)
        assert dataset["cost_components"].shape == (1, 9, 3)
        assert dataset["legal"].all()
        assert not any("target" in key for key in dataset.files)
    with np.load(experiment / "prepared/arrays/synthetic.npz", allow_pickle=False) as cached:
        assert set(cached.files) == {"source", "actions", "rule_baseline"}
        np.testing.assert_array_equal(cached["source"], rgb)
    record = json.loads((experiment / "prepared/records/synthetic.json").read_text())
    assert record["source_only_features_and_actions_complete_before_target_decode"]


def test_data_freeze_pins_approved_view_bytes_without_decoding_and_refuses_overwrite(tmp_path, monkeypatch):
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    row = {"source_id": "synthetic.dng", "group": "group", "split": "train"}
    for kind in ("source", "target"):
        path = tmp_path / (kind + ".png")
        Image.fromarray(source()).save(path)
        row[kind + "_view_path"] = path.name
        row[kind + "_view_sha256"] = data.sha(path)
    manifest_path = experiment / "source_manifest.json"
    manifest_path.write_text(json.dumps({"photos": [row]}))
    dependency = experiment / "synthetic_dependency.py"
    dependency.write_text("frozen implementation identity")
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "HERE", experiment)
    monkeypatch.setattr(data, "freeze_paths", lambda _: [dependency, manifest_path])
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("Freeze may hash but must not decode images"))
    frozen = data.create_freeze(manifest_path)
    assert set(frozen["approved_view_bytes"]) == {"source.png", "target.png"}
    assert frozen["real_pixel_preparation_not_started"]
    assert frozen["environment"]["packages"]["cv2"]
    with pytest.raises(FileExistsError):
        data.create_freeze(manifest_path)
