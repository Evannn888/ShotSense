"""Source-only action features and isolated Expert-C development supervision.

Only an approved manifest's <=960px source/target PNG views may be decoded.
Targets are opened after scene/features/action generation and never cached as
model inputs. Historical RAW, held-out and original expert TIFFs are not read.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import importlib.metadata
import io
import json
from pathlib import Path
import re
import sys
import time
import platform

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT)) if str(ROOT) not in sys.path else None

VERSION = "photo-action-data-v1"
ACTION_IDS = (
    "original", "technical_balanced", "balanced_portra400_70",
    "balanced_fuji400h_70", "balanced_teal_70", "strong_manual",
    "strong_portra400_70", "strong_fuji400h_70", "strong_teal_70",
)
SUBJECTS = ("people", "natural_landscape", "indoor_room", "urban_architecture",
            "animal_pet", "food", "object_still_life", "document_graphic")
LIGHTING = ("daylight", "overcast", "sunset_sunrise", "night", "indoor_artificial",
            "indoor_natural", "underexposed_daylight")
VIEWS = ("full_frame", "center_crop")
QUANTILES = (.1, .25, .5, .75, .9)
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
NEW_FULL_FRACTION_LIMIT = .001
COST_COMPONENT_NAMES = ("pooled32_rgb_l1", "encoded_luma_quantile_l1", "rgb_channel_mean_l1")
SOURCE_FEATURE_NAMES = tuple(
    [f"rgb_mean_{c}" for c in "rgb"] + [f"rgb_std_{c}" for c in "rgb"]
    + [f"encoded_luma_quantile_{q}" for q in QUANTILES]
    + [f"encoded_luma_histogram_{i}_of_8" for i in range(8)]
)
FEATURE_NAMES = SOURCE_FEATURE_NAMES + tuple(
    f"{view}_{kind}_{label}_raw_cosine"
    for view in VIEWS for kind, labels in (("subject", SUBJECTS), ("lighting", LIGHTING))
    for label in labels
) + ("subject_winner_disagrees", "lighting_winner_disagrees")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pixel_sha(rgb):
    return hashlib.sha256(memoryview(np.ascontiguousarray(rgb)).cast("B")).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        handle.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def validate_pixels(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[-1] != 3 or min(rgb.shape[:2]) < 1):
        raise ValueError("Expected nonempty uint8 RGB pixels")


def load_approved_view(path, expected_sha, root=ROOT):
    """Verify bytes before decoding the exact approved opaque RGB8 PNG view."""
    path = Path(path)
    path = path if path.is_absolute() else Path(root) / path
    if path.suffix.lower() != ".png":
        raise ValueError("Only approved source/target PNG views may be decoded")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError("Approved view byte SHA256 mismatch")
    if len(data) < 29 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[24:26] != bytes((8, 2)):
        raise ValueError("Approved view must be opaque 8-bit RGB PNG")
    with Image.open(io.BytesIO(data)) as image:
        if image.mode != "RGB" or max(image.size) > 960 or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Approved view must be single-frame RGB at most960px")
        if image.getexif().get(274, 1) != 1:
            raise ValueError("Prepared view must already have canonical orientation")
        rgb = np.array(image, dtype=np.uint8)
    return rgb


def bind_scene(source, source_file_sha256, evidence, *, model_sha256, text_sha256):
    validate_pixels(source)
    if not isinstance(evidence, dict) or evidence.get("status") != "available":
        raise ValueError("Available source-only scene inference is required")
    if evidence.get("model_sha256") != model_sha256 or evidence.get("text_sha256") != text_sha256:
        raise ValueError("Scene model/text identity mismatch")
    record = {"source_file_sha256": source_file_sha256,
              "source_pixel_sha256": pixel_sha(source),
              "size": [int(source.shape[1]), int(source.shape[0])],
              "model_sha256": model_sha256, "text_sha256": text_sha256,
              "scene_code_sha256": sha(ROOT / "src/scene_policy.py"),
              "evidence": evidence,
              "input_semantics": "Exact approved source view only; no target input"}
    canonical(record)
    return record


def feature_vector(source, scene_record, source_file_sha256):
    """51 source-only features, without target arguments or target access."""
    validate_pixels(source)
    if (scene_record.get("source_file_sha256") != source_file_sha256
            or scene_record.get("source_pixel_sha256") != pixel_sha(source)
            or scene_record.get("size") != [source.shape[1], source.shape[0]]):
        raise ValueError("Scene evidence is not bound to this exact source")
    evidence = scene_record["evidence"]
    if (evidence.get("status") != "available"
            or evidence.get("model_sha256") != scene_record.get("model_sha256")
            or evidence.get("text_sha256") != scene_record.get("text_sha256")
            or scene_record.get("scene_code_sha256") != sha(ROOT / "src/scene_policy.py")):
        raise ValueError("Scene evidence/model/text identity mismatch")
    from src.jpeg_curve_candidate import source_features
    features = source_features(source).tolist()
    winners = {"subject": [], "lighting": []}
    for view in VIEWS:
        for kind, labels in (("subject", SUBJECTS), ("lighting", LIGHTING)):
            score = evidence["views"][view][kind]
            values = []
            for label in labels:
                value = score[label]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not -1 <= value <= 1:
                    raise ValueError("Scene features require finite raw cosine values")
                values.append(float(value))
            features.extend(values)
            winners[kind].append(int(np.argmax(values)))
    features.extend(float(winners[kind][0] != winners[kind][1]) for kind in ("subject", "lighting"))
    output = np.asarray(features, dtype=np.float32)
    if output.shape != (51,) or not np.isfinite(output).all():
        raise ValueError("Expected exactly51 finite source-only features")
    return output


def low_frequency_cost(output, target):
    """Frozen Expert-C proximity surrogate, not perception/naturalness truth."""
    validate_pixels(output)
    validate_pixels(target)
    if output.shape != target.shape:
        raise ValueError("Output/target view dimensions differ")
    a = output.astype(np.float32) / 255
    b = target.astype(np.float32) / 255
    pooled = float(np.abs(cv2.resize(a, (32, 32), interpolation=cv2.INTER_AREA)
                          - cv2.resize(b, (32, 32), interpolation=cv2.INTER_AREA)).mean())
    quantile = float(np.abs(np.quantile(a @ LUMA, QUANTILES)
                            - np.quantile(b @ LUMA, QUANTILES)).mean())
    channel_mean = float(np.abs(a.mean(axis=(0, 1), dtype=np.float64)
                               - b.mean(axis=(0, 1), dtype=np.float64)).mean())
    return {"cost": .60 * pooled + .25 * quantile + .15 * channel_mean,
            "pooled32_rgb_l1": pooled, "encoded_luma_quantile_l1": quantile,
            "rgb_channel_mean_l1": channel_mean}


def action_legality(source, output):
    """Measure source-relative guards without editing or restoring output pixels."""
    validate_pixels(source)
    validate_pixels(output)
    if source.shape != output.shape:
        raise ValueError("Action dimensions differ from source")
    black = int((np.all(output == 0, axis=-1) & ~np.all(source == 0, axis=-1)).sum())
    white = int((np.all(output == 255, axis=-1) & ~np.all(source == 255, axis=-1)).sum())
    full = int((np.any(output == 255, axis=-1) & ~np.any(source == 255, axis=-1)).sum())
    fraction = full / (source.shape[0] * source.shape[1])
    return {"legal": bool(black == 0 and white == 0 and fraction <= NEW_FULL_FRACTION_LIMIT),
            "new_all_black_pixels": black, "new_all_white_pixels": white,
            "new_any_full_channel_pixel_positions": full,
            "new_any_full_channel_fraction": fraction,
            "limit": NEW_FULL_FRACTION_LIMIT}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def renderer_dependencies():
    technical = load_module("photo_action_frozen_technical", ROOT / "artifacts/experiments/style_recipe_v1/technical_base.py")
    manual = load_module("photo_action_frozen_manual", ROOT / "artifacts/experiments/style_recipe_v3_manual/technical_manual.py")
    lut = load_module("photo_action_frozen_hald", ROOT / "artifacts/experiments/style_lut_comparison_v1/lut_engine.py")
    asset_root = ROOT / "artifacts/experiments/style_recipe_v3_manual/assets"
    manifest = json.loads((asset_root / "manifest.json").read_text())
    tables = {}
    for item in manifest["assets"]:
        if item["id"] in ("kodak_portra_400", "fuji_400h"):
            path = asset_root / item["local_path"]
            if sha(path) != item["sha256"]:
                raise ValueError("Frozen LUT bytes changed")
            tables[item["id"]] = lut.load_hald_png(path, metadata=item)
    if set(tables) != {"kodak_portra_400", "fuji_400h"}:
        raise ValueError("Two frozen LUT assets required")
    return technical, manual, lut, tables


def render_actions(source, evidence, dependencies):
    """Existing exact nine frontend recipes; no supervised inputs accepted."""
    from src.film_style import analyze_style, compose
    technical, manual, lut, tables = dependencies
    before = pixel_sha(source)
    balanced_plan = technical.analyze_technical(source, evidence=None, mode="balanced")
    balanced_meta, balanced = technical.apply_technical(source, balanced_plan)
    strong_plan = manual.analyze_manual(source)
    strong_meta, strong = manual.apply_manual(source, strong_plan)
    actions = [source.copy()]
    plans = {"balanced": balanced_plan, "strong": strong_plan}
    for base, version in ((balanced, technical.VERSION), (strong, manual.VERSION)):
        actions.append(base)
        actions.append(lut.apply_hald_uint8(base, tables["kodak_portra_400"], amount=.7))
        actions.append(lut.apply_hald_uint8(base, tables["fuji_400h"], amount=.7))
        style = analyze_style(source, "teal_orange", technical_base=base, technical_version=version)
        _, teal = compose(source, style, technical_base=base, technical_version=version,
                          technical_strength=1., style_strength=.7)
        actions.append(teal)
    rule_plan = technical.analyze_technical(source, evidence=evidence, mode="auto")
    rule_meta, rule = technical.apply_technical(source, rule_plan)
    if pixel_sha(source) != before or not np.array_equal(actions[0], source):
        raise ValueError("Action rendering mutated immutable source")
    return np.stack(actions), rule, {"balanced": balanced_meta, "strong": strong_meta,
                                    "plans": plans, "rule_plan": rule_plan, "rule": rule_meta}


def freeze_paths(source_manifest):
    from src.scene_policy import BUNDLE
    paths = [HERE / "data_pipeline.py", HERE / "test_data_pipeline.py", HERE / "PROTOCOL.md",
             Path(source_manifest), ROOT / "src/scene_policy.py", ROOT / "src/jpeg_curve_candidate.py",
             ROOT / "src/global_tone.py", ROOT / "src/film_style.py", ROOT / "src/adaptive_lut.py",
             ROOT / "artifacts/experiments/style_recipe_v1/technical_base.py",
             ROOT / "artifacts/experiments/style_recipe_v3_manual/technical_manual.py",
             ROOT / "artifacts/experiments/style_lut_comparison_v1/lut_engine.py",
             ROOT / "frontend/build_data.py", BUNDLE / "mobileclip2_s0_image_fp32.onnx",
             BUNDLE / "text_embeddings.npy"]
    assets = ROOT / "artifacts/experiments/style_recipe_v3_manual/assets"
    paths.append(assets / "manifest.json")
    manifest = json.loads((assets / "manifest.json").read_text())
    paths.extend(assets / a["local_path"] for a in manifest["assets"]
                 if a["id"] in ("kodak_portra_400", "fuji_400h"))
    return paths


def create_freeze(source_manifest):
    source_manifest = Path(source_manifest).resolve()
    manifest = json.loads(source_manifest.read_text())
    rows = manifest["photos"]
    if not rows or any(row["split"] not in ("train", "val") for row in rows):
        raise ValueError("Approved development train/val manifest required")
    identifiers = [row["source_id"] for row in rows]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate source identifiers")
    group_splits = {}
    views = {}
    for row in rows:
        group = str(row["group"])
        if group in group_splits and group_splits[group] != row["split"]:
            raise ValueError("Source group crosses train/val")
        group_splits[group] = row["split"]
        for kind in ("source", "target"):
            name, expected = row[f"{kind}_view_path"], row[f"{kind}_view_sha256"]
            if Path(name).is_absolute() or not (ROOT / name).resolve().is_relative_to(ROOT):
                raise ValueError("Approved view must be project-relative")
            if Path(name).suffix.lower() != ".png" or sha(ROOT / name) != expected:
                raise ValueError("Approved view must match pinned PNG bytes")
            views[name] = expected
    document = {"version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
                "real_pixel_preparation_not_started": True, "action_ids": list(ACTION_IDS),
                "feature_names": list(FEATURE_NAMES),
                "source_manifest_path": str(source_manifest.relative_to(ROOT)),
                "source_manifest_sha256": sha(source_manifest),
                "approved_view_bytes": views,
                "environment": {"python": sys.version, "platform": platform.platform(),
                                "packages": {"numpy": np.__version__, "Pillow": Image.__version__,
                                             "cv2": cv2.__version__,
                                             "torch": importlib.metadata.version("torch"),
                                             "onnxruntime": importlib.metadata.version("onnxruntime")}},
                "files": {str(p.relative_to(ROOT)): sha(p) for p in freeze_paths(source_manifest)}}
    write_json(HERE / "data_freeze.json", document)
    return document


def verify_freeze():
    document = json.loads((HERE / "data_freeze.json").read_text())
    if document["action_ids"] != list(ACTION_IDS) or document["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("Frozen action/feature contract changed")
    for name, expected in document["files"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen data preparation dependency changed: " + name)
    return document


def prepare(source_manifest):
    """Run once after root protocol and source-selection audit have been frozen."""
    from src.scene_policy import analyze_scene, MODEL_SHA, TEXT_SHA
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    frozen = verify_freeze()
    source_manifest = Path(source_manifest).resolve()
    if (str(source_manifest.relative_to(ROOT)) != frozen["source_manifest_path"]
            or sha(source_manifest) != frozen["source_manifest_sha256"]):
        raise ValueError("Preparation manifest differs from frozen approved manifest")
    manifest = json.loads(source_manifest.read_text())
    rows = manifest["photos"]
    output = HERE / "prepared"
    output.mkdir(exist_ok=False)
    (output / "records").mkdir()
    (output / "arrays").mkdir()
    dependencies = renderer_dependencies()
    features, costs, legal, rules, records, components, rule_components = [], [], [], [], [], [], []
    began = time.perf_counter()
    for index, row in enumerate(rows):
        if row["split"] not in ("train", "val"):
            raise ValueError("Only inherited train/val developer rows may be decoded")
        pid = Path(row["source_id"]).stem
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", pid):
            raise ValueError("Unsafe source identifier")
        verify_freeze()
        source = load_approved_view(row["source_view_path"], row["source_view_sha256"])
        source_identity = pixel_sha(source)
        evidence = analyze_scene(source)
        scene = bind_scene(source, row["source_view_sha256"], evidence,
                           model_sha256=MODEL_SHA, text_sha256=TEXT_SHA)
        feature = feature_vector(source, scene, row["source_view_sha256"])
        actions, rule, renderer = render_actions(source, evidence, dependencies)
        guards = [action_legality(source, a) for a in actions]
        # Target is first decoded here: source features and actions already exist.
        target = load_approved_view(row["target_view_path"], row["target_view_sha256"])
        action_costs = [low_frequency_cost(a, target) for a in actions]
        rule_cost = low_frequency_cost(rule, target)
        if not guards[0]["legal"] or not np.array_equal(source, actions[0]):
            raise ValueError("Identity action must remain exactly source and legal")
        if pixel_sha(source) != source_identity:
            raise ValueError("Source was mutated during preparation")
        for key in ("source", "target"):
            if sha(ROOT / row[f"{key}_view_path"]) != row[f"{key}_view_sha256"]:
                raise ValueError("Approved input changed during preparation")
        array_path = output / "arrays" / (pid + ".npz")
        np.savez_compressed(array_path, source=source, actions=actions, rule_baseline=rule)
        record = {"source_id": row["source_id"], "split": row["split"], "group": row["group"],
                  "source_view_path": row["source_view_path"],
                  "source_view_sha256": row["source_view_sha256"],
                  "source_pixel_sha256": source_identity,
                  "target_supervision_path": row["target_view_path"],
                  "target_supervision_sha256": row["target_view_sha256"],
                  "size": scene["size"], "scene": scene,
                  "attributes": row.get("attributes", {}),
                  "features": feature.tolist(), "feature_names": list(FEATURE_NAMES),
                  "source_only_features_and_actions_complete_before_target_decode": True,
                  "target_never_in_model_input_or_array_cache": True,
                  "action_ids": list(ACTION_IDS), "costs": action_costs, "guards": guards,
                  "action_pixel_sha256": [pixel_sha(a) for a in actions],
                  "rule_baseline": {"cost": rule_cost, "guards": action_legality(source, rule),
                                    "pixel_sha256": pixel_sha(rule)},
                  "renderer": renderer, "array_path": str(array_path.relative_to(HERE)),
                  "array_sha256": sha(array_path)}
        write_json(output / "records" / (pid + ".json"), record)
        records.append({"source_id": row["source_id"], "path": f"records/{pid}.json",
                        "sha256": sha(output / "records" / (pid + ".json"))})
        features.append(feature)
        costs.append([c["cost"] for c in action_costs])
        legal.append([g["legal"] for g in guards])
        rules.append(rule_cost["cost"])
        components.append([[c[name] for name in COST_COMPONENT_NAMES] for c in action_costs])
        rule_components.append([rule_cost[name] for name in COST_COMPONENT_NAMES])
        print(f"Prepared {index + 1}/{len(rows)} {pid}", flush=True)
    np.savez(output / "dataset.npz", features=np.asarray(features, dtype=np.float32),
             costs=np.asarray(costs, dtype=np.float32), legal=np.asarray(legal, dtype=bool),
             rule_costs=np.asarray(rules, dtype=np.float32),
             cost_components=np.asarray(components, dtype=np.float32),
             rule_cost_components=np.asarray(rule_components, dtype=np.float32),
             cost_component_names=np.asarray(COST_COMPONENT_NAMES),
             ids=np.asarray([r["source_id"] for r in rows]), groups=np.asarray([r["group"] for r in rows]),
             splits=np.asarray([r["split"] for r in rows]), action_ids=np.asarray(ACTION_IDS))
    verify_freeze()
    for name, expected in frozen["approved_view_bytes"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Approved source/target bytes changed after preparation")
    write_json(output / "input_reads.json", {
        "photo_pixel_reads": [{"source_id": row["source_id"],
                               "source": row["source_view_path"], "source_sha256": row["source_view_sha256"],
                               "target_supervision_only": row["target_view_path"],
                               "target_sha256": row["target_view_sha256"],
                               "target_opened_after_source_features_and_actions": True} for row in rows],
        "scene_inputs": "Only approved decoded source arrays",
        "no_raw_original_expert_tiff_or_heldout_photo_pixels": True,
        "all_approved_photo_bytes_preserved": True,
    })
    receipt = {"version": VERSION, "count": len(rows), "records": records,
               "source_manifest_sha256": sha(source_manifest), "freeze_sha256": sha(HERE / "data_freeze.json"),
               "dataset_path": "dataset.npz", "dataset_sha256": sha(output / "dataset.npz"),
               "input_reads_path": "input_reads.json", "input_reads_sha256": sha(output / "input_reads.json"),
               "elapsed_seconds": time.perf_counter() - began,
               "target_role": "Expert-C low-frequency supervision only; not naturalness/preference truth",
               "no_raw_original_expert_tiff_or_heldout_pixels_read": True}
    write_json(output / "receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "prepare"))
    parser.add_argument("--source-manifest", type=Path, default=HERE / "source_manifest.json")
    args = parser.parse_args()
    print(json.dumps(create_freeze(args.source_manifest) if args.stage == "freeze" else prepare(args.source_manifest),
                     ensure_ascii=False, indent=2))
