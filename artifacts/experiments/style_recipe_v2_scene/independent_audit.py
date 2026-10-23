"""Independent read-only audit for the frozen scene-evidence technical trial.

No renderer, technical, scene, style, or LUT implementation imports. Source
statistics, evidence normalization/caps and technical crop pixels are literal
reconstructions. LUT crops use an independent float64 eight-corner reference;
one-code half-tie differences from the render's float32 sampler are disclosed.
The model is hash-verified; its inference is not rerun by this audit.
"""
import os
for _thread_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_key] = "1"
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
from pathlib import Path
import platform
import sys
import time
import traceback

import cv2
import numpy as np
from PIL import Image, ImageCms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V1 = HERE.with_name("style_recipe_v1")
CORE = HERE.with_name("style_lut_comparison_v3_raw")
REUSED = ("original", "old_warm_film_70", "old_clean_film_70", "old_teal_orange_70",
          "kodak_portra_400_70", "fuji_400h_70", "technical_auto", "auto_portra400_70")
NEW = ("scene_technical_auto", "scene_portra400_70", "scene_fuji400h_70", "scene_teal_70")
ROUTES = set(REUSED + NEW)
LIGHTING = ("daylight", "overcast", "sunset_sunrise", "night", "indoor_artificial",
            "indoor_natural", "underexposed_daylight")
SUBJECTS = ("people", "natural_landscape", "indoor_room", "urban_architecture",
            "animal_pet", "food", "object_still_life", "document_graphic")
MODEL_REL = "data/user_photo_diagnostics/scene-analysis-research-v1/mobileclip2_s0_image_fp32.onnx"
TEXT_REL = "data/user_photo_diagnostics/scene-analysis-research-v1/text_embeddings.npy"
MODEL_SHA = "3719246574ad6edba0f5c700ed2cea82210d1318f29689355c3db2e165946a90"
TEXT_SHA = "9c08adcf7174338c0d6dcda27d7f8887c7a92c69b11a4048768564f18b40cee7"
RULES_SHA = "63a13de8a2cddb51594a59f736bd47d75867e4d26f8b28e7460e6cd109b80a96"
EXECUTOR_SHA = "d9dbe25b191198026290008d6553c4589173c4b82509bf84ab00b92a28a2f530"
EXPECTED_FREEZE_SHA = "2f5ff851455089781332beba7c4f1bb088c0cc066b5fa8ca06ef05d666952a63"
X = np.asarray([0., .02, .08, .20, .38, .58, .78, .92, 1.], np.float64)
Y = np.asarray([0., .026, .112, .260, .445, .620, .790, .920, 1.], np.float64)
LUMA = np.asarray([.2126, .7152, .0722], np.float32)
PREPROCESS = {
    "source": "exact decoded native baseline uint8 encoded sRGB; no style/WB/extra resize",
    "center_crop": "short side256 bicubic, round-centered256x256 crop",
    "full_frame": "Pillow ImageOps.pad256x256 bicubic gray127 centered",
    "tensor": "float32 NCHW /255; no extra normalization; normalized512D embedding",
    "scores": "cosine against frozen15x512 text vectors; not probabilities/intent",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pixel_sha(a):
    h = hashlib.sha256()
    for y in range(0, len(a), 128):
        h.update(np.ascontiguousarray(a[y:y + 128]).tobytes())
    return h.hexdigest()


def canonical(a):
    return json.dumps(a, sort_keys=True, separators=(",", ":"), allow_nan=False)


def plan_sha(a):
    return hashlib.sha256(canonical(a).encode()).hexdigest()


def local(base, value):
    base = Path(base).resolve()
    p = (base / value).resolve()
    if Path(value).is_absolute() or not p.is_relative_to(base):
        raise ValueError("Non-local path: " + str(value))
    return p


def counts(a, b):
    r = dict.fromkeys(("new_black_pixels", "new_full_pixels", "new_zero_channels",
                       "new_full_channels", "changed_pixels"), 0)
    for y in range(0, len(a), 96):
        s, t = a[y:y + 96], b[y:y + 96]
        r["new_black_pixels"] += int(np.count_nonzero((np.count_nonzero(t, axis=2) == 0) & (np.count_nonzero(s, axis=2) > 0)))
        r["new_full_pixels"] += int(np.count_nonzero((np.max(t, axis=2) == 255) & (np.max(s, axis=2) < 255)))
        r["new_zero_channels"] += int(np.count_nonzero((t == 0) & (s > 0)))
        r["new_full_channels"] += int(np.count_nonzero((t == 255) & (s < 255)))
        r["changed_pixels"] += int(np.count_nonzero(np.any(t != s, axis=2)))
    r["pixel_count"] = int(a.shape[0] * a.shape[1])
    return r


def literal_stats(source):
    h, w = source.shape[:2]
    sample = source[::max(1, (h + 255) // 256), ::max(1, (w + 255) // 256)]
    luma = (sample.astype(np.float32) / 255.) @ LUMA
    effective = luma[(luma >= .035) & (luma <= .85)]
    return {"sample_size": [int(sample.shape[1]), int(sample.shape[0])],
            "encoded_luma_q10_q50_q90": [float(x) for x in np.percentile(luma, [10, 50, 90])],
            "channel_range_p95_codes": float(np.percentile(np.ptp(sample.astype(np.int16), axis=-1), 95)),
            "dark_fraction": float((luma < .035).mean()),
            "midtone_fraction": float(((luma >= .04) & (luma <= .55)).mean()),
            "highlight_fraction": float((luma > .85).mean()),
            "effective_fraction": float(len(effective) / luma.size),
            "effective_median": float(np.median(effective)) if len(effective) else None}


def literal_evidence(evidence):
    if evidence is None:
        return None
    invalid = {"status": "unavailable_or_invalid"}
    if not isinstance(evidence, dict) or evidence.get("status") != "available" or not isinstance(evidence.get("views"), dict):
        return invalid
    views = {}
    for name in ("full_frame", "center_crop"):
        view = evidence["views"].get(name)
        light = view.get("lighting") if isinstance(view, dict) else None
        if not isinstance(light, dict):
            return invalid
        values = {}
        for label in LIGHTING:
            v = light.get(label)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not -1. <= v <= 1.:
                return invalid
            values[label] = float(v)
        views[name] = {"lighting": values}
    return {"status": "available", "views": views}


def literal_scene(normalized):
    if normalized is None:
        return {"kind": "not_supplied", "cap": None, "meaning": "No scene model is invoked."}
    if normalized["status"] != "available":
        return {"kind": "unavailable_or_invalid", "cap": .45}
    views = [normalized["views"][n]["lighting"] for n in ("full_frame", "center_crop")]
    ranks = [sorted(v, key=v.get, reverse=True) for v in views]
    tops = [r[0] for r in ranks]
    if tops == ["night", "night"]:
        kind, cap = "night", .25
    elif any(max(v.values()) - v["sunset_sunrise"] <= .04 for v in views):
        kind, cap = "sunset", .35
    elif tops[0] != tops[1] or any(v[r[0]] - v[r[1]] < .015 for v, r in zip(views, ranks)):
        kind, cap = "uncertain", .45
    else:
        kind, cap = "available_consistent", 1.
    return {"kind": kind, "cap": cap, "top_labels": tops,
            "meaning": "Source cosine evidence limits dose; it is not exposure/intent ground truth."}


def literal_plan(source, evidence):
    stats = literal_stats(source)
    if stats["channel_range_p95_codes"] <= 2.:
        requested, reason = 0., "near_gray_auto_preserved"
    elif stats["dark_fraction"] > .40:
        requested, reason = 0., "dark_dominance_does_not_establish_underexposure"
    elif stats["midtone_fraction"] < .45:
        requested, reason = 0., "insufficient_broad_midtone_support"
    elif stats["effective_median"] is None or stats["effective_median"] >= .30:
        requested, reason = 0., "normal_or_no_effective_midtone_need"
    else:
        requested = min(1., max(0., (.30 - stats["effective_median"]) / .18))
        reason = "broad_dim_midtones_source_heuristic"
    dose = float(requested)
    normalized = literal_evidence(evidence)
    scene = literal_scene(normalized)
    reasons = [reason]
    cap = scene["cap"]
    if cap is None:
        cap = .70
        reasons.append("auto_without_scene_evidence_limited")
    if dose > cap:
        dose = cap
        reasons.append("scene_dose_limited_" + scene["kind"])
    if stats["highlight_fraction"] > .08 and dose > .65:
        dose = .65
        reasons.append("bright_region_dose_limited_not_rejected")
    source_id = {"sha256": pixel_sha(source), "size": [int(source.shape[1]), int(source.shape[0])]}
    curve = {"x": X.tolist(), "y": [float(x + dose * (y - x)) for x, y in zip(X, Y)], "interpolation": "piecewise-linear"}
    return {"version": "technical-base-v1.0.1", "rules_sha256": RULES_SHA,
            "executor_sha256": EXECUTOR_SHA, "source": source_id,
            "mode": "auto", "mode_semantics": "source_distribution_heuristic",
            "requested_dose": float(requested), "dose": float(dose), "reasons": reasons,
            "source_stats": stats, "normalized_evidence": normalized,
            "scene_evidence": scene,
            "tone_plan": {"version": "global-tone-v1", "source": source_id,
                          "domain": "display-sRGB encoded channel values; weighted encoded-luma proxy, not physical EV",
                          "curve": curve, "suggestion": "identity" if dose == 0 else "bounded_readability_base", "reasons": reasons},
            "max_encoded_rgb_gain": 1.4,
            "semantics": "Fixed global encoded-sRGB readability lift; camera WB unchanged. Not face relighting, physical EV, highlight recovery, neutral correction or an artistic S curve."}


def literal_technical(source, dose):
    if dose == 0:
        return source.copy()
    yy = X + float(dose) * (Y - X)
    pix = source.astype(np.float32) / np.float32(255.)
    lum = pix @ LUMA
    mapped = np.interp(lum, X, yy).astype(np.float32)
    target = lum + (mapped - lum)
    gain = target / np.maximum(lum, np.float32(1e-8))
    ceiling = np.where(np.any(source == 255, axis=-1), 1., 254. / 255.)
    gain = np.minimum(gain, ceiling / np.maximum(np.max(pix, axis=-1), np.float32(1e-8)))
    result = (np.clip(pix * gain[..., None], 0., 1.) * 255. + .5).astype(np.uint8)
    bad = ((np.count_nonzero(result, axis=2) == 0) & (np.count_nonzero(source, axis=2) > 0)) | ((np.max(result, axis=2) == 255) & (np.max(source, axis=2) < 255))
    result[bad] = source[bad]
    return result


def load_table(path):
    with Path(path).open("rb") as f:
        header = f.read(29)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[24:26] != bytes((16, 2)):
        raise ValueError("Expected frozen 16-bit truecolor Hald")
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr.dtype != np.uint16 or bgr.shape != (512, 512, 3):
        raise ValueError("Unexpected Hald shape/dtype")
    return (bgr[..., ::-1].reshape(64, 64, 64, 3).astype(np.float32) / np.float32(65535.)).astype(np.float64)


def independent_lut_reference(rgb, table):
    p = rgb.astype(np.float64) / 255. * 63.
    low = np.floor(p).astype(np.intp)
    fraction = p - low
    result = np.zeros(rgb.shape, np.float64)
    for rb in (0, 1):
        for gb in (0, 1):
            for bb in (0, 1):
                r = np.minimum(low[..., 0] + rb, 63)
                g = np.minimum(low[..., 1] + gb, 63)
                b = np.minimum(low[..., 2] + bb, 63)
                weight = (fraction[..., 0] if rb else 1 - fraction[..., 0]) * (fraction[..., 1] if gb else 1 - fraction[..., 1]) * (fraction[..., 2] if bb else 1 - fraction[..., 2])
                result += table[b, g, r] * weight[..., None]
    return np.floor(rgb.astype(np.float64) * .3 + result * 255. * .7 + .5).clip(0, 255).astype(np.uint8)


def bounded_gain(source, target):
    for y in range(0, len(source), 128):
        original, result = source[y:y + 128], target[y:y + 128]
        if np.any(result < original) or np.any(result.astype(np.float64) > original.astype(np.float64) * 1.4 + .501):
            return False
    return True


def literal_runtime():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("numpy", "Pillow", "onnxruntime", "opencv-python-headless", "torch", "colour-science")},
            "provider": "CPUExecutionProvider", "ort_intra_op_threads": 1,
            "ort_inter_op_threads": 1, "workers": 2, "library_threads": 1}


def run():
    started = time.perf_counter()
    receipt_path = HERE / "run_receipt.json"
    if not receipt_path.is_file():
        raise RuntimeError("Scene trial aggregate receipt is not complete; audit not started")
    cv2.setNumThreads(1)
    controls = {"freeze": HERE / "freeze.json", "receipt": receipt_path,
                "sources": HERE / "source_candidates.json", "before": V1 / "before_source_manifest.json",
                "v1_freeze": V1 / "freeze.json", "v1_receipt": V1 / "run_receipt.json", "core_receipt": CORE / "run_receipt.json"}
    control_sha = {key: sha(path) for key, path in controls.items()}
    frozen, receipt, sources = read(controls["freeze"]), read(receipt_path), read(controls["sources"])
    v1_frozen = read(controls["v1_freeze"])
    v1 = read(controls["v1_receipt"])
    v1_by_id = {r["id"]: r for r in v1["photos"]}
    core = read(controls["core_receipt"])
    core_by_id = {r["id"]: r for r in core["photos"]}
    errors, checks = [], 0

    def check(condition, label, **detail):
        nonlocal checks
        checks += 1
        if not condition:
            errors.append({"check": label, **detail})
        return bool(condition)

    rows = sources["photos"]
    by_id = {r["id"]: r for r in rows}
    records = receipt["photos"]
    check(len(rows) == len(by_id) == 24 and len({r["raw_sha256"] for r in rows}) == 24, "24 unique sources")
    check(len(records) == len({r["id"] for r in records}) == 24 and {r["id"] for r in records} == set(by_id), "24 scene record source IDs")
    check(receipt["photo_count"] == 24 and receipt["native_output_count"] == 288 and receipt["route_order"] == list(REUSED + NEW), "288 outputs/ordered12 route schema")
    check(receipt["freeze_sha256"] == control_sha["freeze"] == EXPECTED_FREEZE_SHA and receipt["all_frozen_files_unchanged"] is True, "scene freeze binding to independently recorded pre-run hash")
    check(frozen["version"] == receipt["version"] == "scene-evidence-trial-v2.0.0" and frozen["inference_not_started"] is True,
          "scene version and pre-inference freeze marker")
    check(frozen["runtime"] == literal_runtime() and frozen["preprocessing"] == PREPROCESS, "frozen runtime/preprocessing contract")
    nested_valid = check(control_sha["v1_freeze"] == frozen["files"].get(controls["v1_freeze"].relative_to(ROOT).as_posix()), "nested v1 freeze hash binding")
    check(control_sha["before"] == v1_frozen["files"].get(controls["before"].relative_to(ROOT).as_posix()), "production snapshot via frozen v1 lineage")
    check(sources == read(V1 / "source_candidates.json") == read(CORE / "source_candidates.json"), "scene source manifest exact v1/core identity")

    # Establish all 13 TRAIN memberships before reading any DNG/cache bytes.
    refs = sources["split_manifests"]
    expected_refs = {"data/processed/splits.json", "data/processed/model_vnext/splits.json",
                     *{p.relative_to(ROOT).as_posix() for p in (ROOT / "artifacts/experiments/model_vnext").glob("*/split_manifest.json")}}
    check(len(refs) == 13 and {r["path"] for r in refs} == expected_refs, "all13 training split references")
    intersection, split_valid = None, nested_valid
    for ref in refs:
        path = local(ROOT, ref["path"])
        actual = sha(path)
        split_valid = check(actual == ref["sha256"] == v1_frozen["files"].get(ref["path"]), "split hash via frozen v1 lineage", path=ref["path"]) and split_valid
        groups = read(path)["splits"]
        train = {s.lower() for s in groups["train"]}
        other = {s.lower() for k, vals in groups.items() if k != "train" for s in vals}
        split_valid = check(not train.intersection(other), "split train/nontrain disjoint", path=ref["path"]) and split_valid
        intersection = train if intersection is None else intersection & train
    check(len(intersection or []) == sources["strict_train_intersection_count"], "strict training intersection count")
    authorized = {}
    for row in rows:
        raw, base = local(ROOT, row["raw_path"]), local(ROOT, row["path"])
        valid = (split_valid and row["split"] == "train" and row["raw_id"].lower() in intersection
                 and raw.name.lower() == row["raw_id"].lower() and raw.parent == (ROOT / "data/raw/dngs").resolve()
                 and raw.suffix.lower() == ".dng" and base.is_relative_to(CORE / "baselines"))
        if check(valid, "RAW strict TRAIN/root/baseline mapping", id=row["id"]):
            authorized[row["id"]] = (raw, base)
    allowed_data = {p for pair in authorized.values() for p in pair}
    allowed_data.update((ROOT / MODEL_REL, ROOT / TEXT_REL))
    for row in rows:
        if row["id"] in authorized and row.get("cache_path"):
            cache = local(ROOT, row["cache_path"])
            if cache.parent == (ROOT / "data/processed/images").resolve() and cache.stem == Path(row["raw_id"]).stem:
                allowed_data.add(cache)

    def manifest_hashes(mapping, label):
        values = []
        for name, expected in mapping.items():
            try:
                path = local(ROOT, name)
                if name.startswith("data/") and path not in allowed_data and path.suffix.lower() not in (".json", ".npz", ".txt", ".md"):
                    check(False, label + " refused unselected data", path=name)
                    continue
                actual = sha(path)
                ok = check(actual == expected, label + " SHA256", path=name, actual=actual, expected=expected)
                values.append({"path": name, "sha256": actual, "matches": ok})
            except Exception:
                check(False, label + " exception", path=name, traceback=traceback.format_exc())
        return values

    frozen_start = manifest_hashes(frozen["files"], "freeze before")
    before = read(controls["before"])
    protected_start = manifest_hashes(before, "production before")
    for rel, expected in ((MODEL_REL, MODEL_SHA), (TEXT_REL, TEXT_SHA), ("src/global_tone.py", EXECUTOR_SHA)):
        check(sha(ROOT / rel) == expected == frozen["files"].get(rel), "pinned model/text/executor frozen hash", path=rel)
    vectors = np.load(ROOT / TEXT_REL, allow_pickle=False)
    check(vectors.shape == (15, 512) and vectors.dtype == np.float32 and np.isfinite(vectors).all()
          and np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=1e-4), "frozen text embedding shape/norm")
    del vectors
    asset_manifest = read(HERE / "assets/manifest.json")
    check(asset_manifest == read(V1 / "assets/manifest.json") == read(CORE / "assets/manifest.json"), "LUT manifest same frozen assets as v1/core")
    tables, asset_proof = {}, []
    for asset in asset_manifest["assets"]:
        if asset["id"] not in ("kodak_portra_400", "fuji_400h"):
            continue
        path = local(HERE / "assets", asset["local_path"])
        digest = sha(path)
        check(digest == asset["sha256"] == frozen["files"].get(path.relative_to(ROOT).as_posix()), "frozen LUT reference SHA", asset=asset["id"])
        tables[asset["id"]] = load_table(path)
        asset_proof.append({"id": asset["id"], "sha256": digest})

    reports = []
    native_count = crop_count = preview_count = reused_count = tech_crop_count = lut_crop_count = 0
    for rec in records:
        pid = rec["id"]
        report = {"id": pid, "outputs": []}
        reports.append(report)
        if pid not in authorized:
            continue
        row = by_id[pid]
        raw_path, base_path = authorized[pid]
        try:
            raw_hash, base_hash = sha(raw_path), sha(base_path)
            check(raw_hash == row["raw_sha256"] == v1_frozen["files"].get(row["raw_path"])
                  and base_hash == row["sha256"], "RAW/base source hashes with frozen v1 lineage", id=pid)
            with Image.open(base_path) as image:
                check(image.format == "PNG" and image.mode == "RGB" and image.info.get("srgb") == 0, "baseline native sRGB PNG", id=pid)
                source = np.asarray(image).copy()
            size = [source.shape[1], source.shape[0]]
            source_hash = pixel_sha(source)
            v1_rec, core_rec = v1_by_id[pid], core_by_id[pid]
            check(rec["source_kind"] == "raw_baseline" and rec["raw_path"] == row["raw_path"] and rec["raw_sha256"] == raw_hash
                  and rec["source_path"] == row["path"] and rec["source_sha256"] == base_hash
                  and rec["decoded_pixel_sha256"] == source_hash == v1_rec["decoded_pixel_sha256"] == core_rec["decoded_pixel_sha256"]
                  and rec["size"] == size, "scene exact RAW baseline source identity", id=pid)
            check(read(HERE / "results" / pid / "record.json") == rec, "individual/aggregate record identity", id=pid)
            check(rec["prior_record_path"] == f"artifacts/experiments/style_recipe_v1/results/{pid}/record.json"
                  and sha(local(ROOT, rec["prior_record_path"])) == rec["prior_record_sha256"]
                  == frozen["files"].get(rec["prior_record_path"]), "exact prior control record lineage", id=pid)
            check([o["route"] for o in rec["outputs"]] == list(REUSED + NEW), "12 ordered scene routes", id=pid)
            box = rec["roi_box"]
            l, t, r, b = box
            roi = source[t:b, l:r]
            check(box == v1_rec["roi_box"] == core_rec["roi_box"] and roi.shape == (512, 512, 3), "same frozen native512 ROI", id=pid)

            evidence_path = local(HERE, rec["scene_evidence_path"])
            check(rec["scene_evidence_path"] == f"results/{pid}/scene_evidence.json", "source-local evidence path", id=pid)
            evidence_hash = sha(evidence_path)
            wrapper = read(evidence_path)
            check(evidence_hash == rec["scene_evidence_sha256"], "actual evidence file SHA", id=pid)
            expected_source = {"id": pid, "source_id": row["source_id"], "split": "train", "path": row["path"],
                               "file_sha256": base_hash, "decoded_pixel_sha256": source_hash, "size": size,
                               "raw_path": row["raw_path"], "raw_sha256": raw_hash}
            check(wrapper["source"] == expected_source, "evidence generated from exact unstyled RAW baseline", id=pid)
            expected_recognizer = {"version": "scene-aware-natural-v2", "model": "MobileCLIP2-S0", "model_sha256": MODEL_SHA, "text_sha256": TEXT_SHA,
                "scene_code_sha256": frozen["files"]["src/scene_policy.py"], "decoder_code_sha256": frozen["files"]["src/photo_input.py"],
                "technical_code_sha256": frozen["files"]["artifacts/experiments/style_recipe_v1/technical_base.py"],
                "preprocessing": PREPROCESS, "runtime": literal_runtime()}
            payload = {"source": expected_source, "recognizer": expected_recognizer, "freeze_sha256": control_sha["freeze"]}
            check(wrapper["version"] == "scene-evidence-trial-v2.0.0" and wrapper["recognizer"] == expected_recognizer
                  and wrapper["freeze_sha256"] == control_sha["freeze"] and wrapper["cache_key_payload"] == payload
                  and wrapper["cache_key"] == plan_sha(payload), "independent source/model/runtime/freeze cache identity", id=pid)
            evidence = wrapper["evidence"]
            check(evidence.get("status") == "available" and literal_evidence(evidence)["status"] == "available", "real dual-view legal lighting cosines", id=pid)
            if evidence.get("status") == "available":
                check(evidence.get("model") == "MobileCLIP2-S0" and evidence.get("model_sha256") == MODEL_SHA and evidence.get("text_sha256") == TEXT_SHA,
                      "evidence pinned model/text identity", id=pid)
                for view in ("full_frame", "center_crop"):
                    scores = evidence["views"][view].get("subject", {})
                    check(set(scores) == set(SUBJECTS) and all(not isinstance(v, bool) and isinstance(v, (float, int)) and math.isfinite(v) and -1. <= v <= 1. for v in scores.values()), "legal subject cosines", id=pid, view=view)
            check(wrapper["cache_key"] == rec["scene_evidence_cache_key"], "evidence cache key record binding", id=pid)
            expected_plan = literal_plan(source, evidence)
            plan = rec["technical_plans"]["auto"]
            check(set(rec["technical_plans"]) == {"auto"} and canonical(plan) == canonical(expected_plan), "complete independently reconstructed source/evidence auto plan", id=pid)
            check(rec["technical_version"] == "technical-base-v1.0.1", "unchanged technical version", id=pid)
            check(rec["scene_version"] == "scene-aware-natural-v2" and rec["scene_summary"] == expected_plan["scene_evidence"], "scene version/summary exact literal cap", id=pid)
            zero = rec["zero_identity_checks"]
            check(all(zero.get(key) is True for key in ("technical_zero_is_source", "technical_zero_png_roundtrip_exact", "kodak_portra_400_zero_is_technical",
                  "fuji_400h_zero_is_technical", "compose_zero_axes_is_source", "compose_technical_only_is_base")), "renderer zero-axis assertions recorded", id=pid)
            check(zero["technical_zero_metadata"]["source_sha256"] == zero["technical_zero_metadata"]["output_sha256"] == source_hash
                  and zero["technical_zero_metadata"]["strength"] == 0. and zero["technical_zero_metadata"]["identity"] is True,
                  "zero technical metadata exact source endpoint", id=pid)
            reference_crop = literal_technical(roi, expected_plan["dose"])
            report["scene_decision"] = {"dose": expected_plan["dose"], "requested_dose": expected_plan["requested_dose"],
                                        "scene": expected_plan["scene_evidence"], "reasons": expected_plan["reasons"],
                                        "v1_auto_dose": v1_rec["technical_plans"]["auto"]["dose"],
                                        "evidence_path": rec["scene_evidence_path"], "evidence_sha256": evidence_hash}
            technical_pixels = technical_hash = None
            for output in rec["outputs"]:
                route = output["route"]
                oreport = {"route": route}
                report["outputs"].append(oreport)
                try:
                    opaths = {}
                    for key, suffix in (("native_path", ".png"), ("crop_path", ".crop.png"), ("preview_path", ".preview.jpg")):
                        if not check(output[key] == f"results/{pid}/{route}{suffix}", "output path scope", id=pid, route=route, key=key):
                            raise ValueError("Unexpected output path")
                        opaths[key] = local(HERE, output[key])
                    file_hash = sha(opaths["native_path"])
                    check(file_hash == output["file_sha256"], "native file SHA", id=pid, route=route)
                    for key, field in (("crop_path", "crop_file_sha256"), ("preview_path", "preview_file_sha256")):
                        check(sha(opaths[key]) == output[field], "crop/preview actual file SHA", id=pid, route=route, field=field)
                    with opaths["native_path"].open("rb") as stream:
                        header = stream.read(29)
                    check(header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR" and header[24:26] == bytes((8, 2)), "native PNG truecolor8 header", id=pid, route=route)
                    with Image.open(opaths["native_path"]) as image:
                        check(image.format == "PNG" and image.mode == "RGB" and list(image.size) == size and image.info.get("srgb") == 0, "native PNG RGB/size/sRGB", id=pid, route=route)
                        pixels = np.asarray(image)
                        check(pixels.dtype == np.uint8 and pixels.shape == source.shape, "native decoded shape/type", id=pid, route=route)
                        phash = pixel_sha(pixels)
                        check(phash == output["pixel_sha256"], "native actual decoded pixel SHA", id=pid, route=route)
                        endpoint = counts(source, pixels)
                        check(endpoint == output["endpoint_counts"], "independent source endpoint counts", id=pid, route=route)
                        for flag in ("native_dimensions_verified", "png_exact_roundtrip", "srgb_marker"):
                            check(output.get(flag) is True, "native render metadata flag", id=pid, route=route, flag=flag)
                        with Image.open(opaths["crop_path"]) as crop:
                            cropped = np.asarray(crop).copy()
                            check(crop.format == "PNG" and crop.mode == "RGB" and crop.size == (512, 512) and crop.info.get("srgb") == 0
                                  and np.array_equal(cropped, pixels[t:b, l:r]), "native crop exact pixels/PNG/sRGB", id=pid, route=route)
                        crop_count += 1
                        if route in REUSED:
                            old = next(o for o in v1_rec["outputs"] if o["route"] == route)
                            for key in opaths:
                                check(sha(opaths[key]) == sha(local(V1, old[key])), "v1 control byte identity", id=pid, route=route, key=key)
                            check(phash == old["pixel_sha256"] and output["metadata"] == old["metadata"] and endpoint == old["endpoint_counts"], "v1 control pixel/metadata/endpoint identity", id=pid, route=route)
                            check(output["reused_from_prior_trial"] is True and output["prior_trial_root"] == "artifacts/experiments/style_recipe_v1", "explicit v1 control reuse lineage", id=pid, route=route)
                            if route == "original":
                                check(phash == source_hash and np.array_equal(pixels, source), "original control equals exact source pixels", id=pid)
                            reused_count += 1
                        else:
                            meta = output["metadata"]
                            check(output["reused_from_prior_trial"] is False and output["reused_from_core"] is False, "new scene route not reused", id=pid, route=route)
                            check(meta["technical_plan"] == plan, "new output exact source/scene technical plan", id=pid, route=route)
                            for key in ("scene_evidence_path", "scene_evidence_sha256", "scene_evidence_cache_key"):
                                check(meta.get(key) == rec[key], "new output evidence lineage", id=pid, route=route, key=key)
                            if route == "scene_technical_auto":
                                technical_pixels, technical_hash = pixels.copy(), phash
                                tm = meta["technical"]
                                check(tm["plan_sha256"] == plan_sha(plan) and tm["source_sha256"] == source_hash and tm["output_sha256"] == phash and tm["strength"] == 1., "scene technical native plan/source/output binding", id=pid)
                                check(np.array_equal(cropped, reference_crop), "literal scene technical crop exact", id=pid)
                                check(bounded_gain(source, pixels), "technical bounded gain/no dimming", id=pid)
                                check(endpoint["new_black_pixels"] == endpoint["new_full_pixels"] == 0, "technical no new black/full pixels", id=pid)
                                tech_crop_count += 1
                            if technical_pixels is None:
                                raise ValueError("Technical endpoint was not processed first")
                            if route != "scene_technical_auto":
                                tech_endpoint = counts(technical_pixels, pixels)
                                check(tech_endpoint == output["technical_endpoint_counts"] and output["technical_endpoint_reference_pixel_sha256"] == technical_hash, "independent technical endpoint counts/reference identity", id=pid, route=route)
                                oreport["technical_endpoint_counts"] = tech_endpoint
                            check(meta.get("technical_pixel_sha256") == technical_hash, "new output exact technical endpoint SHA", id=pid, route=route)
                            if route in ("scene_portra400_70", "scene_fuji400h_70"):
                                aid = "fuji_400h" if "fuji" in route else "kodak_portra_400"
                                check(meta["asset"] == aid and meta["technical_strength"] == 1. and meta["style_strength"] == .7, "scene LUT composition strengths/asset", id=pid, route=route)
                                reference = independent_lut_reference(reference_crop, tables[aid])
                                difference = np.abs(cropped.astype(np.int16) - reference.astype(np.int16))
                                check(int(difference.max()) <= 1, "independent float64 LUT crop within one quantization code", id=pid, route=route, max_abs=int(difference.max()))
                                oreport["independent_lut_reference"] = {"max_abs_code": int(difference.max()), "different_channel_values": int(np.count_nonzero(difference)),
                                    "exact": bool(not np.any(difference)), "meaning": "float64 eight-corner diagnostic versus staged float32; adjacent half-tie quantization differences explicitly retained"}
                                lut_crop_count += 1
                            if route == "scene_teal_70":
                                composed = meta["compose"]
                                check(composed["version"] == "film-style-v2" and composed["preset"] == "teal_orange"
                                      and composed["technical_base_sha256"] == technical_hash == composed["base_sha256"]
                                      and composed["technical_version"] == rec["technical_version"] and composed["technical_strength"] == 1.
                                      and composed["style_strength"] == .7 and composed["source_sha256"] == source_hash
                                      and composed["source_size"] == size and composed["output_sha256"] == phash, "teal exact source/technical/output composition lineage", id=pid)
                                style_plan = meta["style_plan"]
                                check(style_plan["source"] == {"sha256": source_hash, "size": size}
                                      and style_plan["technical_base"] == {"sha256": technical_hash, "size": size, "version": "technical-base-v1.0.1"}
                                      and style_plan["version"] == "film-style-v2" and style_plan["preset"] == "teal_orange"
                                      and plan_sha(style_plan) == composed["plan_sha256"], "teal style plan source/technical/preset/hash binding", id=pid)
                        oreport.update({"file_sha256": file_hash, "pixel_sha256": phash, "endpoint_counts": endpoint})
                    with Image.open(opaths["preview_path"]) as preview:
                        pw, ph = preview.size
                        scale = min(1., 1280 / max(size))
                        icc = preview.info.get("icc_profile")
                        srgb = bool(icc) and "srgb" in ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).lower()
                        check(preview.format == "JPEG" and preview.mode == "RGB" and max(pw, ph) <= 1280
                              and abs(pw - size[0] * scale) <= 1 and abs(ph - size[1] * scale) <= 1 and srgb, "preview size/aspect/no-upsample/sRGB", id=pid, route=route)
                        preview.load()
                        if route in NEW:
                            expected_preview = Image.fromarray(pixels)
                            expected_preview.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                            buf = io.BytesIO()
                            expected_preview.save(buf, format="JPEG", quality=95, subsampling=0, icc_profile=icc)
                            check(hashlib.sha256(buf.getvalue()).hexdigest() == output["preview_file_sha256"], "new preview exact thumbnail/JPEG lineage from native", id=pid, route=route)
                    preview_count += 1
                    native_count += 1
                    del pixels, cropped
                except Exception:
                    check(False, "output audit exception", id=pid, route=route, traceback=traceback.format_exc())
            check(sha(raw_path) == raw_hash == row["raw_sha256"] and sha(base_path) == base_hash == row["sha256"], "RAW/base source unchanged after photo", id=pid)
            check(sha(evidence_path) == evidence_hash, "scene evidence unchanged after photo", id=pid)
            check(set(rec["sheets"]) == {"technical", "warm", "clean", "cinema"}, "four review sheet families", id=pid)
            for family, sheet in rec["sheets"].items():
                for kind, suffix in (("overview", "sheet"), ("detail", "detail")):
                    expected = f"results/{pid}/{family}.{suffix}.jpg"
                    check(sheet[kind] == expected and sha(local(HERE, sheet[kind])) == sheet[kind + "_sha256"], "review sheet file/path/hash", id=pid, family=family, kind=kind)
            del source, technical_pixels
            print("AUDITED", pid, len(report["outputs"]), flush=True)
        except Exception:
            check(False, "photo audit exception", id=pid, traceback=traceback.format_exc())
    check(native_count == crop_count == preview_count == 288, "all288 native/crop/preview audited", native=native_count, crop=crop_count, preview=preview_count)
    check(reused_count == 192 and tech_crop_count == 24 and lut_crop_count == 48, "all controls/technical/LUT-reference covered", reused=reused_count, technical=tech_crop_count, lut=lut_crop_count)
    computed_scene_kinds = {}
    for report in reports:
        if "scene_decision" in report:
            kind = report["scene_decision"]["scene"]["kind"]
            computed_scene_kinds[kind] = computed_scene_kinds.get(kind, 0) + 1
    check(receipt["scene_kind_counts"] == computed_scene_kinds and receipt["scene_available_count"] == 24,
          "receipt scene kind/available counts independently aggregated")
    check(receipt["new_native_output_count"] == 96 and receipt["byte_exact_control_native_count"] == 192,
          "receipt new/control output counts")
    frozen_end = manifest_hashes(frozen["files"], "freeze after")
    protected_end = manifest_hashes(before, "production after")
    for key, path in controls.items():
        check(sha(path) == control_sha[key], "audit control unchanged", control=key)
    return {"status": "passed" if not errors else "failed", "created_utc": datetime.now(timezone.utc).isoformat(),
            "audit_script_sha256": sha(Path(__file__)), "control_sha256": control_sha,
            "scope": "same24 strict TRAIN/development RAW bases; scene model optional evidence; no heldout, network or training",
            "independence": "No renderer/technical/style/LUT/scene implementation imports. Literal source+scene policy and technical crops; float64 independent eight-corner LUT crop references. Model scores are provenance-checked, not independently reinferred; no model semantic or aesthetic accuracy claim.",
            "checks": checks, "photo_count": len(reports), "native_outputs_checked": native_count,
            "crop_outputs_checked": crop_count, "preview_outputs_checked": preview_count,
            "reused_native_outputs_checked": reused_count, "literal_technical_crops_checked": tech_crop_count,
            "independent_lut_reference_crops_checked": lut_crop_count,
            "literal_scene_kind_counts": computed_scene_kinds,
            "freeze_before": frozen_start, "freeze_after": frozen_end,
            "production_before": protected_start, "production_after": protected_end,
            "asset_reference_provenance": asset_proof, "photos": reports, "failures": errors,
            "elapsed_seconds": time.perf_counter() - started}


if __name__ == "__main__":
    try:
        result = run()
    except Exception:
        result = {"status": "failed", "created_utc": datetime.now(timezone.utc).isoformat(),
                  "failures": [{"traceback": traceback.format_exc()}]}
    folder = HERE / "independent_audit_attempts"
    folder.mkdir(exist_ok=True)
    attempt = folder / f"audit-{time.time_ns()}.json"
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    attempt.write_text(encoded)
    (HERE / "independent_native_audit.json").write_text(encoded)
    print(json.dumps({"status": result["status"], "checks": result.get("checks", 0),
                      "native": result.get("native_outputs_checked", 0), "failures": len(result["failures"]),
                      "attempt": str(attempt.relative_to(HERE))}))
    sys.exit(0 if result["status"] == "passed" else 1)
