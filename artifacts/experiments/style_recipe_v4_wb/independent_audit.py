"""Read-only WB-only trial audit; no WB/adapter/renderer/pipeline imports.

This verifies cached evidence lineage and recorded model provenance, not a new
scene/WB model inference. Applied mappings can be reconstructed from accepted
coefficients. Rejected model predictions/coefficients are not available and are
not claimed to have been independently reconstructed.
"""
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback

for _thread_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_key] = "1"

import numpy as np
from PIL import Image, ImageCms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CORE = HERE.with_name("style_lut_comparison_v3_raw")
SCENE = HERE.with_name("style_recipe_v2_scene")
ORDERED_IDS = tuple("raw-" + p for p in ("a2009", "a3663", "a4485", "a3746", "a0903", "a0104", "a0133", "a2375"))
IDS = set(ORDERED_IDS)
ROUTES = ("original", "wb_only")
SCENE_MODEL_SHA = "3719246574ad6edba0f5c700ed2cea82210d1318f29689355c3db2e165946a90"
SCENE_TEXT_SHA = "9c08adcf7174338c0d6dcda27d7f8887c7a92c69b11a4048768564f18b40cee7"
WB_MODEL_SHA = "f237c85fb6fd4f49857a18026dbdb93e57e9871c4e5a505417dfc393c21cc3bb"
WB_REVISION = "d70afa227c94152fd8421db75b3ee6ac06a417dc"
SUBJECTS = ("people", "natural_landscape", "indoor_room", "urban_architecture",
            "animal_pet", "food", "object_still_life", "document_graphic")
LIGHTING = ("daylight", "overcast", "sunset_sunrise", "night", "indoor_artificial",
            "indoor_natural", "underexposed_daylight")
LUMA = np.asarray([.2126, .7152, .0722], np.float32)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pixel_sha(array):
    digest = hashlib.sha256()
    for top in range(0, len(array), 128):
        digest.update(np.ascontiguousarray(array[top:top + 128]).tobytes())
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def local(base, value):
    base = base.resolve()
    path = (base / value).resolve()
    if Path(value).is_absolute() or not path.is_relative_to(base):
        raise ValueError("Non-local path: " + str(value))
    return path


def png_header_ok(path):
    with Path(path).open("rb") as stream:
        header = stream.read(29)
    return (header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR"
            and header[24:26] == bytes((8, 2)))


def literal_policy(source, evidence):
    """Literal scene_limits decisions; no recognizer or production import."""
    limits = {"color_strength": .35, "tone_lift": .15, "shadow_strength": .75}
    result = {"version": "scene-aware-natural-v2", "limits": limits, "reasons": [],
              "status": "restricted" if evidence["status"] == "available" else "recognition_fallback",
              "white_balance": "not applied; illuminant/neutral evidence is unvalidated"}
    if evidence["status"] != "available":
        result["reasons"].append("recognition_unavailable")
        return result
    height, width = source.shape[:2]
    sample = source[::max(1, (height + 255) // 256), ::max(1, (width + 255) // 256)].astype(np.float32) / 255.
    median = float(np.median(sample @ LUMA))
    result["source_display_luma_median"] = median
    views = [evidence["views"][name] for name in ("full_frame", "center_crop")]
    ranks = [sorted(view["lighting"], key=view["lighting"].get, reverse=True) for view in views]

    def restrict(reason, color, tone, shadow):
        result["reasons"].append(reason)
        for key, value in zip(limits, (color, tone, shadow)):
            limits[key] = min(limits[key], value)

    if all(rank[0] == "night" for rank in ranks) and median < .25:
        restrict("night_mood", .10, 0., 0.)
    if any(view["lighting"]["sunset_sunrise"] >= max(view["lighting"].values()) - .02 for view in views):
        restrict("sunset_silhouette", .15, .025, .15)
    if (ranks[0][0] != ranks[1][0] or "underexposed_daylight" in [rank[0] for rank in ranks]
            or any(view["lighting"][rank[0]] - view["lighting"][rank[1]] < .015 for view, rank in zip(views, ranks))):
        restrict("uncertain_lighting", .15, .03, .20)
    if median < .06:
        restrict("very_dark_source", .10, .02, .10)
    sranks = [sorted(view["subject"], key=view["subject"].get, reverse=True) for view in views]
    if all(rank[0] == "document_graphic" and view["subject"][rank[0]] - view["subject"][rank[1]] >= .02
           for view, rank in zip(views, sranks)):
        restrict("document_preserved", 0., 0., 0.)
    if not result["reasons"]:
        result["status"] = "existing_limits"
    return result


def literal_near_gray(source):
    height, width = source.shape[:2]
    sample = source[::max(1, (height + 255) // 256), ::max(1, (width + 255) // 256)].astype(np.float32) / 255.
    return float(np.percentile(np.ptp(sample, axis=-1), 95)) < 2 / 255


def literal_preview(source):
    image = Image.fromarray(source)
    size = tuple(max(1, round(length / max(image.size) * 384)) for length in image.size)
    image = image.resize(size, Image.Resampling.BICUBIC)
    padded = tuple(((length + 15) // 16) * 16 for length in size)
    if padded != size:
        image = image.resize(padded, Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.


def literal_warmth(sample, scene):
    luma = sample @ LUMA
    mask = (luma >= .15) & (luma <= .90) & (np.ptp(sample, axis=-1) <= .22)
    supported = mask.sum() >= 128 and mask.mean() >= .02
    warmth = float((sample[..., 0] - sample[..., 2])[mask].mean()) if supported else None
    lighting = [view["lighting"] for view in scene["views"].values()]
    sunset = any(view["sunset_sunrise"] >= max(view.values()) - .04 for view in lighting)
    indoor = all(view["indoor_artificial"] >= max(view.values()) - .02 for view in lighting)
    return {"protected": bool(supported and warmth > .02 and (sunset or indoor)),
            "candidate_red_minus_blue": warmth, "near_sunset": sunset,
            "both_near_indoor_artificial": indoor}


def literal_neutral_evidence(source, predicted):
    luma, mapped_luma = source @ LUMA, predicted @ LUMA
    chroma, mapped_chroma = source - luma[..., None], predicted - mapped_luma[..., None]
    mask = (luma >= .15) & (luma <= .90) & (np.ptp(source, axis=-1) <= .22)
    count = int(mask.sum())
    info = {"candidate_count": count, "candidate_fraction": float(mask.mean())}
    if count < 128 or mask.mean() < .02:
        return "insufficient_neutral_candidates", info
    before, after = float(np.abs(chroma[mask]).mean()), float(np.abs(mapped_chroma[mask]).mean())
    direction = (mapped_chroma - chroma)[mask].mean(axis=0)
    length = float(np.linalg.norm(direction))
    info.update(source_candidate_chroma=before, predicted_candidate_chroma=after,
                mean_chroma_correction=direction.tolist())
    if before < .01 or after > before * .9 or length < .003:
        return "no_supported_neutral_improvement", info
    height, width = mask.shape
    cosines = []
    for ys in (slice(0, height // 2), slice(height // 2, height)):
        for xs in (slice(0, width // 2), slice(width // 2, width)):
            part = mask[ys, xs]
            if part.sum() < 64:
                continue
            vector = (mapped_chroma - chroma)[ys, xs][part].mean(axis=0)
            cosines.append(float(vector @ direction / max(float(np.linalg.norm(vector)) * length, 1e-12)))
    info["quadrant_correction_cosines"] = cosines
    if len(cosines) < 2 or min(cosines) < .5:
        return "spatial_neutral_disagreement", info
    return None, info


def literal_mapping(source, coefficients, tint_only, dtype=np.float32):
    """Independent Hong basis and bounded display-chroma arithmetic."""
    a = source.astype(dtype) / dtype(255.)
    rr, gg, bb = a.reshape(-1, 3).T
    basis = np.column_stack((rr, gg, bb, rr * gg, rr * bb, gg * bb,
                             rr * rr, gg * gg, bb * bb, rr * gg * bb, np.ones_like(rr)))
    coeff = np.asarray(coefficients, dtype=dtype)
    luma = np.asarray([.2126, .7152, .0722], dtype=dtype)
    candidate = np.clip((basis @ coeff).reshape(a.shape), 0, 1)
    delta = candidate - a
    delta -= (delta @ luma)[..., None]
    if tint_only:
        tint = np.asarray([1., -(luma[0] + luma[2]) / luma[1], 1.], dtype=dtype)
        delta = ((delta @ tint) / (tint @ tint))[..., None] * tint
    delta *= .5
    cb = (-.168736 * a[..., 0] - .331264 * a[..., 1] + .5 * a[..., 2] + .5) * 255
    cr = (.5 * a[..., 0] - .418688 * a[..., 1] - .081312 * a[..., 2] + .5) * 255
    weight = (np.clip((cb - 70) / 15, 0, 1) * np.clip((135 - cb) / 10, 0, 1)
              * np.clip((cr - 125) / 15, 0, 1) * np.clip((185 - cr) / 15, 0, 1))
    cap = .04 - .015 * weight
    delta *= np.minimum(1., cap / np.maximum(np.abs(delta).max(axis=-1), 1e-12))[..., None]
    ceiling = np.where(np.any(source == 255, axis=-1), 1., 254 / 255)
    room = np.where(delta > 0, (ceiling[..., None] - a) / np.maximum(delta, 1e-12),
                    np.where(delta < 0, a / np.maximum(-delta, 1e-12), 1))
    delta *= np.clip(room.min(axis=-1), 0, 1)[..., None]
    return (np.clip(a + delta, 0, 1) * 255 + .5).astype(np.uint8)


def independent_counts(source, target):
    legacy = dict.fromkeys(("new_black_pixels", "new_full_pixels", "new_zero_channels", "new_full_channels", "changed_pixels"), 0)
    white = 0
    max_luma32 = max_luma64 = max_channel = max_rb = 0.
    absolute_sum = np.zeros(3, dtype=np.float64)
    for top in range(0, len(source), 128):
        before, after = source[top:top + 128], target[top:top + 128]
        legacy["new_black_pixels"] += int(np.count_nonzero(np.all(after == 0, axis=2) & ~np.all(before == 0, axis=2)))
        legacy["new_full_pixels"] += int(np.count_nonzero(np.any(after == 255, axis=2) & ~np.any(before == 255, axis=2)))
        legacy["new_zero_channels"] += int(np.count_nonzero((after == 0) & (before > 0)))
        legacy["new_full_channels"] += int(np.count_nonzero((after == 255) & (before < 255)))
        legacy["changed_pixels"] += int(np.count_nonzero(np.any(after != before, axis=2)))
        white += int(np.count_nonzero(np.all(after == 255, axis=2) & ~np.all(before == 255, axis=2)))
        change = after.astype(np.float32) - before
        absolute_sum += np.abs(change).sum(axis=(0, 1), dtype=np.float64)
        max_luma32 = max(max_luma32, float(np.abs(change @ LUMA).max()))
        max_luma64 = max(max_luma64, float(np.abs(change.astype(np.float64) @ [.2126, .7152, .0722]).max()))
        max_channel = max(max_channel, float(np.abs(change).max()))
        max_rb = max(max_rb, float(np.abs(change[..., 0] - change[..., 2]).max()))
    legacy["pixel_count"] = int(source.shape[0] * source.shape[1])
    return {"endpoint_counts": legacy, "new_all_white_pixels": white,
            "maximum_luma_change_codes_float32": max_luma32,
            "maximum_luma_change_codes_float64": max_luma64,
            "maximum_channel_change_codes": max_channel,
            "maximum_red_minus_blue_change_codes": max_rb,
            "mean_absolute_channel_change_codes": (absolute_sum / legacy["pixel_count"]).tolist()}


def valid_scores(evidence):
    try:
        canonical(evidence)
        if evidence["status"] != "available":
            return evidence["status"] == "unavailable"
        if set(evidence["views"]) != {"full_frame", "center_crop"}:
            return False
        for view in evidence["views"].values():
            for field, labels in (("subject", SUBJECTS), ("lighting", LIGHTING)):
                if tuple(view[field]) != labels:
                    return False
                for value in view[field].values():
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not -1 <= value <= 1:
                        return False
        return (evidence["model"] == "MobileCLIP2-S0" and evidence["model_sha256"] == SCENE_MODEL_SHA
                and evidence["text_sha256"] == SCENE_TEXT_SHA)
    except (KeyError, TypeError, ValueError):
        return False


def audit_cache(check, row, source_hash, size, cache, scene_record, scene_freeze):
    source = {"id": row["id"], "source_id": row["source_id"], "split": "train", "path": row["path"],
              "file_sha256": row["sha256"], "decoded_pixel_sha256": source_hash, "size": size,
              "raw_path": row["raw_path"], "raw_sha256": row["raw_sha256"]}
    pid = row["id"]
    check(cache["source"] == source, "cache exact original source/file/pixels/size/RAW", id=pid)
    payload = cache["cache_key_payload"]
    check(payload == {"source": source, "recognizer": cache["recognizer"], "freeze_sha256": cache["freeze_sha256"]},
          "cache complete canonical payload/top-level binding", id=pid)
    check(canonical_sha(payload) == cache["cache_key"] == scene_record["scene_evidence_cache_key"],
          "independent canonical scene cache key", id=pid)
    check(cache["freeze_sha256"] == sha(SCENE / "freeze.json") == "2f5ff851455089781332beba7c4f1bb088c0cc066b5fa8ca06ef05d666952a63",
          "cache pinned parent scene freeze", id=pid)
    recognizer = cache["recognizer"]
    check(recognizer["version"] == "scene-aware-natural-v2" and recognizer["model"] == "MobileCLIP2-S0"
          and recognizer["model_sha256"] == SCENE_MODEL_SHA and recognizer["text_sha256"] == SCENE_TEXT_SHA,
          "scene recognizer version/model/text identity", id=pid)
    check(recognizer["scene_code_sha256"] == sha(ROOT / "src/scene_policy.py") == scene_freeze["files"]["src/scene_policy.py"]
          and recognizer["decoder_code_sha256"] == sha(ROOT / "src/photo_input.py") == scene_freeze["files"]["src/photo_input.py"],
          "cache scene/decoder actual code hashes", id=pid)
    technical_name = "artifacts/experiments/style_recipe_v1/technical_base.py"
    check(recognizer["technical_code_sha256"] == scene_freeze["files"][technical_name] == sha(ROOT / technical_name),
          "cache recorded prior technical-code provenance", id=pid)
    check(recognizer["preprocessing"] == scene_freeze["preprocessing"] and recognizer["runtime"] == scene_freeze["runtime"],
          "cache original preprocessing/runtime context", id=pid)
    evidence = cache["evidence"]
    check(valid_scores(evidence) and evidence["status"] == "available", "cached complete finite source cosine scores", id=pid)
    return evidence


def audit_wb_lineage(check, source, evidence, wrapper, wb, output_hash, output_counts, pid):
    """Check real decision lineage; do not invent unavailable rejected outputs."""
    policy = literal_policy(source, evidence)
    if wrapper.get("status") == "fallback":
        check(wb.get("reason") == "candidate_fallback" and "error" in wrapper,
              "explicit source-preserving outer wrapper fallback", id=pid)
    else:
        check(wrapper["scene_analysis"] == evidence and wrapper["scene_policy"] == policy,
              "wrapper exact cached scene/literal source policy", id=pid)
    check(wrapper["white_balance"] == wb, "complete WB nested/standalone metadata identity", id=pid)
    check(wb["version"] == "bounded-deepwb-v2" and wb["status"] in ("applied", "skipped", "fallback"),
          "existing bounded WB version/status", id=pid)
    check(wrapper["source_sha256"] == pixel_sha(source) and wrapper["color_base_sha256"] == output_hash,
          "saved color endpoint bound to color_base, not discarded tone output", id=pid)
    if "source_pixels_sha256" in wb:
        check(wb["source_pixels_sha256"] == pixel_sha(source), "WB exact input pixel hash", id=pid)
    applied = wb.get("applied") is True
    check(applied == (wb["status"] == "applied"), "WB applied flag/status agreement", id=pid)
    report = {"status": wb["status"], "applied": applied, "reason": wb.get("reason"),
              "actually_changed_pixels": output_counts["endpoint_counts"]["changed_pixels"],
              "not_recomputed": "Scene/WB model outputs are not rerun. Rejected predictions/coefficients were not returned and are not reconstructed."}
    if not applied:
        check(output_counts["endpoint_counts"]["changed_pixels"] == 0 and output_hash == pixel_sha(source),
              "all skipped/fallback color endpoints exact source identity", id=pid)
    if wb.get("reason") == "near_gray_source":
        check(literal_near_gray(source), "near-gray wrapper gate independently supported", id=pid)
    elif wb.get("reason") == "candidate_fallback":
        check(wrapper.get("status") == "fallback" and "error" in wrapper,
              "wrapper fallback distinguished from model rejection", id=pid)
    else:
        early = None
        if evidence["status"] != "available":
            early = "recognition_unavailable"
        elif "document_preserved" in policy["reasons"]:
            early = "document_preserved"
        elif policy["source_display_luma_median"] < .06:
            early = "very_dark_source"
        elif (policy["source_display_luma_median"] < .25 and all(
                max(view["lighting"], key=view["lighting"].get) == "night" for view in evidence["views"].values())):
            early = "two_view_dark_night_retained"
        if early:
            check(wb["status"] == "skipped" and wb["reason"] == early,
                  "independent WB pre-inference preservation gate", id=pid, expected=early)
        if "warm_evidence" in wb:
            warmth = literal_warmth(literal_preview(source), evidence)
            check(wb["warm_evidence"] == warmth, "independent native-source WB warmth gate", id=pid)
            report["independent_warm_evidence"] = warmth
            attempts = wb.get("candidate_attempts")
            if attempts is not None:
                allowed = ["tint_only"] if warmth["protected"] else ["full_chroma", "tint_only"]
                modes = [attempt["mode"] for attempt in attempts]
                check(modes == allowed[:len(modes)], "warm-protected candidate mode/order lineage", id=pid)
                if wb["status"] == "applied":
                    check(bool(attempts) and attempts[-1]["reason"] is None and attempts[-1]["mode"] == wb["mode"]
                          and all(attempt["reason"] is not None for attempt in attempts[:-1]),
                          "applied first accepted candidate lineage", id=pid)
                elif wb["status"] == "skipped":
                    check(modes == allowed and bool(attempts) and attempts[-1]["reason"] == wb["reason"]
                          and all(attempt["reason"] is not None for attempt in attempts),
                          "exhausted rejected candidates/reason lineage", id=pid)
                report["candidate_modes"] = modes
                # The neutral mask and source chroma do not depend on model
                # predictions; verify them even for rejected candidates.
                sample = literal_preview(source)
                y = sample @ LUMA
                mask = (y >= .15) & (y <= .90) & (np.ptp(sample, axis=-1) <= .22)
                for index, attempt in enumerate(attempts):
                    info = attempt["evidence"]
                    support = int(mask.sum())
                    check(info["candidate_count"] == support and info["candidate_fraction"] == float(mask.mean()),
                          "independent source-neutral mask support", id=pid, attempt=index)
                    if support < 128 or mask.mean() < .02:
                        reported_reason = "insufficient_neutral_candidates"
                    else:
                        before = float(np.abs((sample - y[..., None])[mask]).mean())
                        check(info["source_candidate_chroma"] == before,
                              "independent source-neutral chroma", id=pid, attempt=index)
                        after = info["predicted_candidate_chroma"]
                        vector = np.asarray(info["mean_chroma_correction"])
                        check(np.isfinite(after) and after >= 0 and vector.shape == (3,) and np.isfinite(vector).all(),
                              "reported candidate correction metrics finite", id=pid, attempt=index)
                        if before < .01 or after > before * .9 or np.linalg.norm(vector.astype(np.float32)) < .003:
                            reported_reason = "no_supported_neutral_improvement"
                        else:
                            cosines = info["quadrant_correction_cosines"]
                            reported_reason = "spatial_neutral_disagreement" if len(cosines) < 2 or min(cosines) < .5 else None
                    check(attempt["reason"] == reported_reason, "reported candidate metrics/reason consistency", id=pid, attempt=index)
                if attempts:
                    check(wb["neutral_evidence"] == attempts[-1]["evidence"], "last candidate neutral-evidence lineage", id=pid)
    for key, value in (("model_sha256", WB_MODEL_SHA), ("model_revision", WB_REVISION)):
        if key in wb:
            check(wb[key] == value, "recorded existing WB model identity", id=pid, field=key)
    if applied:
        coefficients = np.asarray(wb["coefficients"], dtype=np.float32)
        check(coefficients.shape == (11, 3) and np.isfinite(coefficients).all()
              and wb["rank"] == 11 and np.isfinite(wb["condition"]) and wb["condition"] <= 1e6,
              "accepted finite full-rank recorded polynomial", id=pid)
        check(wb["model_sha256"] == WB_MODEL_SHA and wb["model_revision"] == WB_REVISION
              and wb["output_pixels_sha256"] == output_hash and wb["mode"] in ("full_chroma", "tint_only")
              and wb["reason"] == "consistent_bounded_neutral_correction",
              "applied WB output/model/mode/reason binding", id=pid)
        guard = wb["guards"]
        check(guard["new_black_pixel_positions"] == output_counts["endpoint_counts"]["new_black_pixels"]
              and guard["new_full_pixel_positions"] == output_counts["endpoint_counts"]["new_full_pixels"]
              and guard["maximum_luma_change_codes"] == output_counts["maximum_luma_change_codes_float32"]
              and guard["maximum_channel_change_codes"] == output_counts["maximum_channel_change_codes"],
              "full native WB guards independently measured", id=pid)
        check(guard["row_chunk"] == 128 and guard["blend"] == .5 and guard["channel_cap"] == .04
              and guard["skin_color_proxy_cap"] == .025 and guard["tint_only"] is (wb["mode"] == "tint_only"),
              "unchanged WB renderer protection constants", id=pid)
        if wb["mode"] == "tint_only":
            check(output_counts["maximum_red_minus_blue_change_codes"] <= 1.,
                  "tint-only R-B retained within final quantization", id=pid)
        report["accepted_coefficients_execution_dtype"] = "float32; literal frozen input/lstsq contract, not encoded by JSON lists"
    return report


def literal_mapping_chunks(source, coefficients, tint_only, dtype):
    return np.concatenate([literal_mapping(source[top:top + 128], coefficients, tint_only, dtype)
                           for top in range(0, len(source), 128)], axis=0)


def difference_report(actual, expected):
    difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    return {"max_abs_code": int(difference.max()), "different_channel_values": int(np.count_nonzero(difference)),
            "channel_value_count": int(difference.size), "exact": bool(not np.any(difference))}


def source_stats(source):
    height, width = source.shape[:2]
    sample = source[::max(1, (height + 255) // 256), ::max(1, (width + 255) // 256)].astype(np.float32) / 255.
    luma = sample @ LUMA
    return {"sample_size": [int(sample.shape[1]), int(sample.shape[0])],
            "encoded_luma_q10_q50_q90": [float(value) for value in np.percentile(luma, [10, 50, 90])],
            "mean_encoded_rgb": [float(value) for value in sample.mean(axis=(0, 1))],
            "meaning": "source-only encoded-sRGB statistics, not illuminant or physical exposure"}


def run():
    started = time.perf_counter()
    receipt_path = HERE / "run_receipt.json"
    if not receipt_path.is_file():
        raise RuntimeError("Complete WB receipt not available; no photo audit started")
    control_paths = {"freeze": HERE / "freeze.json", "receipt": receipt_path,
                     "sources": HERE / "source_candidates.json", "before": HERE / "before_source_manifest.json",
                     "source_validation": HERE / "source_validation.json",
                     "validation_tests": HERE / "evidence_validation_tests.json",
                     "scene_freeze": SCENE / "freeze.json", "scene_receipt": SCENE / "run_receipt.json",
                     "scene_sources": SCENE / "source_candidates.json"}
    control_sha = {key: sha(path) for key, path in control_paths.items()}
    frozen, receipt, sources = read(control_paths["freeze"]), read(receipt_path), read(control_paths["sources"])
    scene_freeze = read(control_paths["scene_freeze"])
    scene_sources = read(control_paths["scene_sources"])
    scene_records = {row["id"]: row for row in read(control_paths["scene_receipt"])["photos"]}
    source_validation, tests = read(control_paths["source_validation"]), read(control_paths["validation_tests"])
    failures, checks = [], 0

    def check(condition, label, **details):
        nonlocal checks
        checks += 1
        if not condition:
            failures.append({"check": label, **details})
        return bool(condition)

    rows = sources["photos"]
    by_id = {row["id"]: row for row in rows}
    source_rows = {row["id"]: row for row in scene_sources["photos"]}
    records = receipt["photos"]
    check(len(rows) == len(by_id) == 8 and [row["id"] for row in rows] == list(ORDERED_IDS)
          and len({row["raw_sha256"] for row in rows}) == 8, "exact8 ordered unique RAW sources")
    check(len(records) == 8 and [rec["id"] for rec in records] == list(ORDERED_IDS), "exact8 ordered receipt photo IDs")
    check(all(row == source_rows[row["id"]] for row in rows), "selected source rows exact prior scene identity")
    check(receipt["photo_count"] == 8 and receipt["native_output_count"] == 16
          and receipt["new_native_output_count"] == 8 and receipt["byte_exact_original_control_count"] == 8
          and receipt["route_order"] == list(ROUTES) and receipt["discarded_adjusted_outputs_saved"] == 0,
          "16native two-route WB-only scope")
    check(frozen["WB_inference_not_started"] is True and frozen["photo_count"] == 8
          and frozen["selected_ids"] == list(ORDERED_IDS) and frozen["route_order"] == list(ROUTES),
          "frozen pre-WB selection/scope")
    check(receipt["freeze_sha256"] == control_sha["freeze"] and receipt["all_frozen_files_unchanged"] is True,
          "receipt exact pre-render freeze binding")
    check(control_sha["scene_freeze"] == frozen["prior_scene_freeze_sha256"]
          == "2f5ff851455089781332beba7c4f1bb088c0cc066b5fa8ca06ef05d666952a63"
          and control_sha["scene_receipt"] == frozen["prior_scene_receipt_sha256"]
          == "4e8b5d8810237e76a42dc063d864005f6c76872f89f314d53e292916009e11fc",
          "pinned parent scene freeze/receipt")
    check(sources["parent_source_manifest_sha256"] == control_sha["scene_sources"], "prior source-manifest binding")
    check(tests["status"] == "passed" and tests["check_count"] == len(tests["tests"]) == 88
          and all(item["pass"] is True for item in tests["tests"]) and tests["cross_source_rejections"] == 56
          and tests["model_session_construction_calls"] == 0 and tests["wb_inference_performed"] is False
          and tests["scene_inference_performed"] is False,
          "frozen88 evidence-binding/no-inference tests")
    check(tests["test_code_sha256"] == sha(HERE / "test_evidence_binding.py")
          and tests["adapter_sha256"] == sha(HERE / "evidence_binding.py"), "current binding tests/code hashes")
    check(source_validation["status"] == "passed_before_WB_inference"
          and source_validation["wb_inference_performed"] is False
          and source_validation["scene_inference_performed"] is False
          and len(source_validation["photos"]) == 8, "source validation pre-inference scope")
    validations = {item["source"]["id"]: item for item in source_validation["photos"]}
    for key, path in control_paths.items():
        if key not in ("freeze", "receipt"):
            check(frozen["files"].get(path.relative_to(ROOT).as_posix()) == control_sha[key],
                  "audit control evidence frozen", control=key)

    # Verify all TRAIN memberships before any original RAW file is hashed.
    refs = sources["split_manifests"]
    expected_refs = {"data/processed/splits.json", "data/processed/model_vnext/splits.json",
                     *{path.relative_to(ROOT).as_posix() for path in
                       (ROOT / "artifacts/experiments/model_vnext").glob("*/split_manifest.json")}}
    check(len(refs) == 13 and {ref["path"] for ref in refs} == expected_refs, "all13 TRAIN split metadata references")
    split_valid, intersection = True, None
    for ref in refs:
        path = local(ROOT, ref["path"])
        split_valid = check(sha(path) == ref["sha256"] == frozen["files"].get(ref["path"]),
                            "all13 split hashes directly frozen", path=ref["path"]) and split_valid
        groups = read(path)["splits"]
        train = {value.lower() for value in groups["train"]}
        other = {value.lower() for name, values in groups.items() if name != "train" for value in values}
        split_valid = check(not train.intersection(other), "split TRAIN/nonTRAIN disjoint", path=ref["path"]) and split_valid
        intersection = train if intersection is None else intersection & train
    check(len(intersection or []) == sources["strict_train_intersection_count"] == 3318, "strict13 TRAIN intersection count")
    authorized = {}
    for row in rows:
        raw, base = local(ROOT, row["raw_path"]), local(ROOT, row["path"])
        valid = (split_valid and row["split"] == "train" and row["source_kind"] == "raw_baseline"
                 and row["raw_id"].lower() in intersection and raw.name.lower() == row["raw_id"].lower()
                 and raw.parent == (ROOT / "data/raw/dngs").resolve() and raw.suffix.lower() == ".dng"
                 and base == (CORE / "baselines" / row["id"] / "base.png").resolve())
        if check(valid, "exact TRAIN RAW/base root mapping", id=row["id"]):
            authorized[row["id"]] = (raw, base)
    allowed_raw = {pair[0] for pair in authorized.values()}
    model_paths = {ROOT / "data/external_models/deep_white_balance/awb_fp32.onnx",
                   ROOT / "data/user_photo_diagnostics/scene-analysis-research-v1/mobileclip2_s0_image_fp32.onnx",
                   ROOT / "data/user_photo_diagnostics/scene-analysis-research-v1/text_embeddings.npy"}

    def manifest_hashes(mapping, label):
        values = []
        for name, expected in mapping.items():
            try:
                path = local(ROOT, name)
                if (name.startswith("data/") and path.suffix.lower() not in (".json", ".txt", ".md")
                        and path not in allowed_raw and path not in model_paths):
                    check(False, label + " refused nonselected data bytes", path=name)
                    continue
                actual = sha(path)
                ok = check(actual == expected, label + " SHA256", path=name, actual=actual, expected=expected)
                values.append({"path": name, "sha256": actual, "matches": ok})
            except Exception:
                check(False, label + " exception", path=name, traceback=traceback.format_exc())
        return values

    before = read(control_paths["before"])
    check(len(before) == 12 and before == read(CORE / "before_source_manifest.json"), "original12 production protection manifest")
    for path in ROOT.glob("src/*.py"):
        check(path.relative_to(ROOT).as_posix() in frozen["files"], "all production Python source protected", path=str(path.relative_to(ROOT)))
    for name, digest in before.items():
        check(frozen["files"].get(name) == digest, "original production file SHA retained in freeze", path=name)
    freeze_before = manifest_hashes(frozen["files"], "freeze before")
    production_before = manifest_hashes(before, "production before")
    for path, expected in ((ROOT / "data/external_models/deep_white_balance/awb_fp32.onnx", WB_MODEL_SHA),
                           (ROOT / "data/user_photo_diagnostics/scene-analysis-research-v1/mobileclip2_s0_image_fp32.onnx", SCENE_MODEL_SHA),
                           (ROOT / "data/user_photo_diagnostics/scene-analysis-research-v1/text_embeddings.npy", SCENE_TEXT_SHA)):
        check(sha(path) == expected == frozen["files"].get(path.relative_to(ROOT).as_posix()),
              "actual frozen model/text bytes, no model execution", path=str(path.relative_to(ROOT)))
    wb_manifest = read(ROOT / "data/external_models/deep_white_balance/manifest.json")
    check(wb_manifest["revision"] == WB_REVISION and wb_manifest["files"]["awb_fp32.onnx"]["sha256"] == WB_MODEL_SHA,
          "existing WB manifest/model revision")

    reports = []
    native_count = crop_count = preview_count = reused_count = applied_count = mapping_count = identity_count = 0
    reason_counts = {}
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
            check(raw_hash == row["raw_sha256"] == frozen["files"].get(row["raw_path"])
                  and base_hash == row["sha256"] == frozen["files"].get(row["path"]), "directly frozen RAW/base source hashes", id=pid)
            with Image.open(base_path) as image:
                check(image.format == "PNG" and image.mode == "RGB" and image.info.get("srgb") == 0
                      and png_header_ok(base_path), "original fixed-base native RGB8/sRGB", id=pid)
                source = np.asarray(image).copy()
            size = [source.shape[1], source.shape[0]]
            source_hash = pixel_sha(source)
            core_path = CORE / "results" / pid / "record.json"
            core_record = read(core_path)
            scene_record = scene_records[pid]
            check(read(SCENE / "results" / pid / "record.json") == scene_record,
                  "prior scene record/receipt identity", id=pid)
            check(read(HERE / "results" / pid / "record.json") == rec, "WB aggregate/individual record identity", id=pid)
            check(rec["source_kind"] == "raw_baseline" and rec["split"] == "train" and rec["source_id"] == row["source_id"]
                  and rec["raw_path"] == row["raw_path"] and rec["raw_sha256"] == raw_hash
                  and rec["source_path"] == row["path"] and rec["source_sha256"] == base_hash and rec["size"] == size
                  and rec["decoded_pixel_sha256"] == source_hash == core_record["decoded_pixel_sha256"],
                  "WB exact source/RAW/native-base identity", id=pid)
            for field in ("category", "source_path", "source_sha256", "decoded_pixel_sha256", "size", "icc_converted", "roi_box", "roi_reason"):
                check(rec[field] == core_record[field], "core source/ROI field identity", id=pid, field=field)
            check(rec["source_stats"] == source_stats(source), "independent source-only statistics", id=pid)
            left, top, right, bottom = rec["roi_box"]
            roi = source[top:bottom, left:right]
            check(0 <= left < right <= size[0] and 0 <= top < bottom <= size[1] and roi.shape == (512, 512, 3),
                  "same frozen native512 ROI", id=pid)
            cache_path = local(HERE, rec["scene_evidence_path"])
            prior_cache_path = SCENE / "results" / pid / "scene_evidence.json"
            cache_hash = sha(cache_path)
            check(rec["scene_evidence_path"] == f"results/{pid}/scene_evidence.json"
                  and cache_hash == rec["scene_evidence_sha256"] == sha(prior_cache_path) == scene_record["scene_evidence_sha256"]
                  == frozen["files"].get(prior_cache_path.relative_to(ROOT).as_posix()),
                  "local cached scene exact prior frozen file bytes", id=pid)
            cache = read(cache_path)
            evidence = audit_cache(check, row, source_hash, size, cache, scene_record, scene_freeze)
            proof = rec["evidence_binding"]
            check(proof == validations[pid] and proof["status"] == "exact_prior_source_bound_evidence_validated"
                  and proof["source"] == cache["source"] and proof["recognizer"] == cache["recognizer"]
                  and proof["scene_evidence_path"] == prior_cache_path.relative_to(ROOT).as_posix()
                  and proof["scene_evidence_sha256"] == cache_hash and proof["scene_cache_key"] == rec["scene_cache_key"] == cache["cache_key"]
                  and proof["scene_parent_freeze_sha256"] == control_sha["scene_freeze"]
                  and proof["scene_parent_receipt_sha256"] == control_sha["scene_receipt"] and proof["actual_result_key"] == "evidence",
                  "actual per-photo evidence proof/prevalidation lineage", id=pid)
            check([output["route"] for output in rec["outputs"]] == list(ROUTES), "two exact ordered output routes", id=pid)
            discarded = rec["discarded_adjusted"]
            wrapper, wb = rec["wrapper_metadata"], rec["wb_metadata"]
            check(discarded["persisted"] is False and discarded["displayed"] is False and discarded["counted_as_route"] is False
                  and discarded["pixel_sha256_diagnostic_only"] == wrapper["output_sha256"], "third adjusted endpoint discarded, separate diagnostic hash", id=pid)
            expected_names = {"original.png", "original.preview.jpg", "original.crop.png", "wb_only.png", "wb_only.preview.jpg", "wb_only.crop.png",
                              "scene_evidence.json", "record.json", "wb.sheet.jpg", "wb.detail.jpg"}
            check({path.name for path in (HERE / "results" / pid).iterdir()} == expected_names,
                  "only two native routes persisted, no hidden adjusted image", id=pid)
            for output in rec["outputs"]:
                route = output["route"]
                output_report = {"route": route}
                report["outputs"].append(output_report)
                try:
                    paths = {}
                    for field, suffix, key in (("native_path", ".png", "file_sha256"),
                                               ("crop_path", ".crop.png", "crop_file_sha256"),
                                               ("preview_path", ".preview.jpg", "preview_file_sha256")):
                        if not check(output[field] == f"results/{pid}/{route}{suffix}", "output path scope", id=pid, route=route, field=field):
                            raise ValueError("Unexpected output path")
                        paths[field] = local(HERE, output[field])
                        check(sha(paths[field]) == output[key], "native/crop/preview exact file SHA256", id=pid, route=route, field=field)
                    with Image.open(paths["native_path"]) as image:
                        check(image.format == "PNG" and image.mode == "RGB" and list(image.size) == size
                              and image.info.get("srgb") == 0 and png_header_ok(paths["native_path"]),
                              "native opaque RGB8/geometry/sRGB", id=pid, route=route)
                        pixels = np.asarray(image)
                        output_hash = pixel_sha(pixels)
                        check(pixels.dtype == np.uint8 and pixels.shape == source.shape and output_hash == output["pixel_sha256"],
                              "native dtype/decoded pixel hash", id=pid, route=route)
                        measured = independent_counts(source, pixels)
                        check(measured["endpoint_counts"] == output["endpoint_counts"], "independent all-native endpoint counts", id=pid, route=route)
                        # These are strict actual-output guards, with no +/-1 code allowance.
                        check(measured["endpoint_counts"]["new_black_pixels"] == 0
                              and measured["endpoint_counts"]["new_full_pixels"] == 0
                              and measured["maximum_luma_change_codes_float32"] <= .501
                              and measured["maximum_channel_change_codes"] <= 10.501,
                              "strict actual native WB endpoint/luma/channel guards", id=pid, route=route)
                        for flag in ("native_dimensions_verified", "png_exact_roundtrip", "srgb_marker"):
                            check(output.get(flag) is True, "native roundtrip/render metadata", id=pid, route=route, flag=flag)
                        with Image.open(paths["crop_path"]) as crop:
                            cropped = np.asarray(crop).copy()
                            check(crop.format == "PNG" and crop.mode == "RGB" and crop.size == (512, 512)
                                  and crop.info.get("srgb") == 0 and png_header_ok(paths["crop_path"])
                                  and np.array_equal(cropped, pixels[top:bottom, left:right]), "native512 crop exact pixels/RGB8/sRGB", id=pid, route=route)
                        crop_count += 1
                        if route == "original":
                            old = next(item for item in core_record["outputs"] if item["route"] == "original")
                            for field in paths:
                                old_path = local(CORE, old[field])
                                check(sha(paths[field]) == sha(old_path) == frozen["files"].get(old_path.relative_to(ROOT).as_posix()),
                                      "original control exact core file bytes", id=pid, field=field)
                            check(output_hash == source_hash and measured["endpoint_counts"]["changed_pixels"] == 0
                                  and output["reused_from_core"] is True and output["metadata"] == old["metadata"],
                                  "original control pixels/metadata identity", id=pid)
                            reused_count += 1
                        else:
                            check(output["reused_from_core"] is False and output_hash == rec["pure_color_pixel_sha256"] == wrapper["color_base_sha256"],
                                  "new WB-only saved pure-color endpoint hash", id=pid)
                            meta = output["metadata"]
                            check(meta["endpoint"] == "second correct return: color_base only" and meta["color_strength"] == 1.
                                  and meta["lighting_strength"] == 0. and meta["wb_metadata"] == wb
                                  and meta["pure_color_pixel_sha256"] == output_hash and meta["scene_cache_key"] == cache["cache_key"]
                                  and meta["scene_evidence_sha256"] == cache_hash and meta["adjusted_endpoint_discarded"] is True,
                                  "WB-only output metadata exact endpoint/evidence/no-tone binding", id=pid)
                            lineage = audit_wb_lineage(check, source, evidence, wrapper, wb, output_hash, measured, pid)
                            report["wb_lineage"] = lineage
                            check(rec["wb_status"] == wb["status"] and rec["wb_reason"] == wb.get("reason"), "summary WB status/reason lineage", id=pid)
                            expected_change = {**measured["endpoint_counts"],
                                "maximum_channel_change_codes": measured["maximum_channel_change_codes"],
                                "maximum_encoded_luma_change_codes": measured["maximum_luma_change_codes_float32"],
                                "mean_absolute_channel_change_codes": measured["mean_absolute_channel_change_codes"],
                                "new_allwhite_pixels_measured_only": measured["new_all_white_pixels"],
                                "changed_fraction": measured["endpoint_counts"]["changed_pixels"] / measured["endpoint_counts"]["pixel_count"],
                                "identity": measured["endpoint_counts"]["changed_pixels"] == 0}
                            check(rec["change_stats"] == expected_change, "complete independently measured WB change statistics", id=pid)
                            identity_count += int(expected_change["identity"])
                            reason_counts[wb.get("reason")] = reason_counts.get(wb.get("reason"), 0) + 1
                            if wb.get("applied"):
                                applied_count += 1
                                check(rec["applied_coefficients_execution_dtype"] == "float32", "recorded actual coefficient execution dtype", id=pid)
                                coefficients = wb["coefficients"]
                                tint_only = wb["mode"] == "tint_only"
                                f32 = literal_mapping_chunks(roi, coefficients, tint_only, np.float32)
                                f64 = literal_mapping_chunks(roi, coefficients, tint_only, np.float64)
                                delta32, delta64 = difference_report(cropped, f32), difference_report(cropped, f64)
                                check(delta32["max_abs_code"] <= 1, "independent float32 Hong crop within final rounding code", id=pid, **delta32)
                                check(delta64["max_abs_code"] <= 1, "independent float64 Hong diagnostic within final rounding code", id=pid, **delta64)
                                report["independent_mapping_reference"] = {"float32": delta32, "float64": delta64,
                                    "actual_native_guards": "strict; reference rounding tolerance never relaxes actual endpoint/luma/channel checks"}
                                sample = literal_preview(source)
                                sample_u8 = np.rint(sample * 255).astype(np.uint8)
                                preview_candidate = literal_mapping_chunks(sample_u8, coefficients, tint_only, np.float32)
                                preview_reason, preview_info = literal_neutral_evidence(sample, preview_candidate.astype(np.float32) / 255.)
                                check(preview_reason is None, "accepted preview reconstructed from recorded coefficients supports neutral gate", id=pid, reason=preview_reason)
                                report["accepted_preview_reconstruction"] = {"reason": preview_reason, "evidence": preview_info,
                                    "scope": "accepted coefficients only; model prediction/least-squares fit not rerun"}
                                mapping_count += 1
                            else:
                                check(rec["applied_coefficients_execution_dtype"] is None, "no invented coefficients for rejected WB", id=pid)
                            zero = rec["identity_checks"]
                            check(zero["recompose_0_0_exact_source"] is True and zero["recompose_1_0_exact_color_base"] is True
                                  and zero["zero_metadata"]["source_sha256"] == source_hash
                                  and zero["zero_metadata"]["output_sha256"] == source_hash
                                  and zero["zero_metadata"]["color_strength"] == zero["zero_metadata"]["lighting_strength"] == 0.
                                  and zero["pure_color_recompose_metadata"]["output_sha256"] == output_hash
                                  and zero["pure_color_recompose_metadata"]["color_strength"] == 1.
                                  and zero["pure_color_recompose_metadata"]["lighting_strength"] == 0.,
                                  "recorded separate axes/source and pure-color recomposition lineage", id=pid)
                        output_report.update(file_sha256=output["file_sha256"], pixel_sha256=output_hash, **measured)
                        del pixels, cropped
                    with Image.open(paths["preview_path"]) as preview:
                        width, height = preview.size
                        scale = min(1., 1280 / max(size))
                        icc = preview.info.get("icc_profile")
                        srgb = bool(icc) and "srgb" in ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).lower()
                        check(preview.format == "JPEG" and preview.mode == "RGB" and max(width, height) <= 1280
                              and abs(width - size[0] * scale) <= 1 and abs(height - size[1] * scale) <= 1 and srgb,
                              "preview dimensions/no upsample/aspect/sRGB ICC", id=pid, route=route)
                        preview.load()
                        preview_count += 1
                    native_count += 1
                except Exception:
                    check(False, "output audit exception", id=pid, route=route, traceback=traceback.format_exc())
            for kind, suffix in (("overview", ".sheet.jpg"), ("detail", ".detail.jpg")):
                sheet = rec["sheets"]["wb"]
                path = local(HERE, sheet[kind])
                check(path == (HERE / "results" / pid / ("wb" + suffix)).resolve()
                      and sha(path) == sheet[kind + "_sha256"], "local WB sheet link/hash", id=pid, kind=kind)
            check(sha(raw_path) == raw_hash == row["raw_sha256"] and sha(base_path) == base_hash == row["sha256"],
                  "RAW/base source hashes unchanged after photo", id=pid)
            report.update(raw_sha256=raw_hash, base_sha256=base_hash, source_pixel_sha256=source_hash,
                          scene_cache_key=cache["cache_key"], scene_file_sha256=cache_hash)
            del source
            print("AUDITED", pid, wb["status"], wb.get("reason"), flush=True)
        except Exception:
            check(False, "photo audit exception", id=pid, traceback=traceback.format_exc())
    check(native_count == crop_count == preview_count == 16 and reused_count == 8,
          "all16 native/crop/preview and8 original controls audited", native=native_count, crop=crop_count, preview=preview_count, originals=reused_count)
    check(applied_count == mapping_count == receipt["wb_applied_count"] and identity_count == receipt["pure_color_identity_count"]
          and reason_counts == receipt["reason_counts"], "applied/reference/identity/reason summary exact", applied=applied_count, references=mapping_count, identity=identity_count)
    freeze_after = manifest_hashes(frozen["files"], "freeze after")
    production_after = manifest_hashes(before, "production after")
    for key, path in control_paths.items():
        check(sha(path) == control_sha[key], "audit control unchanged", control=key)
    return {"status": "passed" if not failures else "failed", "created_utc": datetime.now(timezone.utc).isoformat(),
            "audit_script_sha256": sha(Path(__file__)), "control_sha256": control_sha,
            "scope": "same8 already reviewed RAW TRAIN development sources, WB-only feasibility; no automatic/default or preference acceptance",
            "independence": "No renderer, adapter, WB, pipeline or model imports/execution; literal cache/policy/warm/source-neutral checks and accepted Hong mapping reconstruction",
            "limitations": "Frozen source-bound scene scores are validated, not rerun. Accepted coefficients are reconstructed, not the WB network or least-squares fit. Rejected predictions/coefficients were not returned; their candidate numerical correctness is not independently proved. Recorded reason consistency and source-neutral support are checked without inventing those outputs.",
            "checks": checks, "photo_count": len(reports), "native_outputs_checked": native_count,
            "crop_outputs_checked": crop_count, "preview_outputs_checked": preview_count,
            "original_control_outputs_checked": reused_count, "wb_applied_count": applied_count,
            "independent_accepted_mapping_crops_checked": mapping_count, "pure_color_identity_count": identity_count,
            "reason_counts": reason_counts, "freeze_file_count": len(frozen["files"]),
            "freeze_before": freeze_before, "freeze_after": freeze_after,
            "production_before": production_before, "production_after": production_after,
            "photos": reports, "failures": failures, "elapsed_seconds": time.perf_counter() - started}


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

