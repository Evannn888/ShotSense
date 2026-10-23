"""Read-only manual trial audit; no renderer/manual/style/LUT helper imports.

The fixed manual plan and native crop are independently reconstructed from
literal rules. LUT crops use native uint16 tables and a float64 eight-corner
reference; adjacent final quantization-code differences are exposed explicitly.
"""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import traceback
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageCms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = HERE.with_name("style_recipe_v1")
CORE = HERE.with_name("style_lut_comparison_v3_raw")
IDS = {"raw-" + p for p in ("a0072", "a0133", "a0472", "a1305", "a1417", "a1603",
                            "a1788", "a2009", "a2754", "a3663", "a3746", "a4485")}
REUSED = ("original", "old_warm_film_70", "old_clean_film_70", "old_teal_orange_70",
          "technical_balanced", "balanced_portra400_70", "balanced_fuji400h_70", "balanced_teal_70")
NEW = ("strong_manual", "strong_portra400_70", "strong_fuji400h_70", "strong_teal_70")
ROUTE_ORDER = REUSED + NEW
X = np.asarray([0., .02, .08, .20, .38, .58, .78, .92, 1.], np.float64)
Y = np.asarray([0., .04, .16, .34, .55, .73, .84, .93, 1.], np.float64)
LUMA = np.asarray([.2126, .7152, .0722], np.float32)
MANUAL_VERSION = "technical-manual-v1.0.0"
MODE = "explicit_manual_stronger"
DOMAIN = "display-sRGB encoded channel values; weighted encoded-luma proxy, not physical EV"
EXECUTOR_SHA = "d9dbe25b191198026290008d6553c4589173c4b82509bf84ab00b92a28a2f530"
REASON = "explicit_manual_choice_not_an_underexposure_judgment"
SEMANTICS = ("Explicit manual global display-sRGB encoded-luma lift with common RGB gain "
             "and channel headroom. No automatic choice, model, scene evidence, WB, face "
             "relighting, physical EV, highlight recovery, denoising or sharpening.")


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


def plan_sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def local(base, value):
    base = base.resolve()
    path = (base / value).resolve()
    if Path(value).is_absolute() or not path.is_relative_to(base):
        raise ValueError("Non-local path: " + str(value))
    return path


def literal_plan(source_hash, size):
    curve = {"x": X.tolist(), "y": Y.tolist(), "interpolation": "piecewise-linear"}
    rules = {
        "mode": MODE, "dose": 1.0, "curve": curve,
        "max_prequantization_encoded_rgb_gain": 2.0, "strength_interval": [0.0, 1.0],
        "input": "opaque uint8 RGB display-sRGB; original source only", "domain": DOMAIN,
        "executor_version": "global-tone-v1", "executor_path": "src/global_tone.py",
        "executor_sha256": EXECUTOR_SHA, "reason": REASON, "semantics": SEMANTICS,
    }
    binding = {"sha256": source_hash, "size": size}
    return {
        "schema_version": 1, "version": MANUAL_VERSION, "mode": MODE,
        "mode_semantics": "explicit_manual_choice", "source": binding,
        "dose": 1.0, "max_encoded_rgb_gain": 2.0, "rules_sha256": plan_sha(rules),
        "executor_sha256": EXECUTOR_SHA, "executor_version": "global-tone-v1",
        "executor_path": "src/global_tone.py",
        "tone_plan": {"version": "global-tone-v1", "source": binding, "domain": DOMAIN,
                      "curve": curve, "suggestion": MODE, "reasons": [REASON]},
        "semantics": SEMANTICS,
    }


def literal_manual_crop(source):
    # Fixed literal curve, common gain, per-pixel headroom, one quantization.
    pixels = source.astype(np.float32) / np.float32(255.)
    luma = pixels @ LUMA
    mapped = np.interp(luma, X, Y).astype(np.float32)
    target = luma + (mapped - luma)
    gain = target / np.maximum(luma, np.float32(1e-8))
    ceiling = np.where(np.any(source == 255, axis=-1), 1., 254. / 255.)
    gain = np.minimum(gain, ceiling / np.maximum(np.max(pixels, axis=-1), np.float32(1e-8)))
    result = (np.clip(pixels * gain[..., None], 0., 1.) * 255. + .5).astype(np.uint8)
    bad = ((np.count_nonzero(result, axis=2) == 0) & (np.count_nonzero(source, axis=2) > 0))
    bad |= (np.max(result, axis=2) == 255) & (np.max(source, axis=2) < 255)
    result[bad] = source[bad]
    return result


def independent_counts(source, target):
    legacy = dict.fromkeys(("new_black_pixels", "new_full_pixels", "new_zero_channels",
                           "new_full_channels", "changed_pixels"), 0)
    new_all_white = 0
    bounded_manual_gain = True
    for top in range(0, len(source), 96):
        before, after = source[top:top + 96], target[top:top + 96]
        legacy["new_black_pixels"] += int(np.count_nonzero(
            (np.count_nonzero(after, axis=2) == 0) & (np.count_nonzero(before, axis=2) > 0)))
        legacy["new_full_pixels"] += int(np.count_nonzero(
            (np.max(after, axis=2) == 255) & (np.max(before, axis=2) < 255)))
        legacy["new_zero_channels"] += int(np.count_nonzero((after == 0) & (before > 0)))
        legacy["new_full_channels"] += int(np.count_nonzero((after == 255) & (before < 255)))
        legacy["changed_pixels"] += int(np.count_nonzero(np.any(after != before, axis=2)))
        new_all_white += int(np.count_nonzero(
            np.all(after == 255, axis=2) & ~np.all(before == 255, axis=2)))
        if np.any(after < before) or np.any(after.astype(np.float64) > before.astype(np.float64) * 2.0 + .501):
            bounded_manual_gain = False
    legacy["pixel_count"] = int(source.shape[0] * source.shape[1])
    return legacy, new_all_white, bounded_manual_gain


def load_table(path):
    with Path(path).open("rb") as stream:
        header = stream.read(29)
    if (header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR"
            or header[24:26] != bytes((16, 2))):
        raise ValueError("Expected frozen native 16-bit truecolor Hald")
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.dtype != np.uint16 or bgr.shape != (512, 512, 3):
        raise ValueError("Unexpected Hald shape/dtype")
    return bgr[..., ::-1].reshape(64, 64, 64, 3).astype(np.float64) / 65535.


def independent_lut_reference(rgb, table):
    position = rgb.astype(np.float64) / 255. * 63.
    low = np.floor(position).astype(np.intp)
    fraction = position - low
    result = np.zeros(rgb.shape, np.float64)
    for red in (0, 1):
        for green in (0, 1):
            for blue in (0, 1):
                rr = np.minimum(low[..., 0] + red, 63)
                gg = np.minimum(low[..., 1] + green, 63)
                bb = np.minimum(low[..., 2] + blue, 63)
                weight = ((fraction[..., 0] if red else 1 - fraction[..., 0])
                          * (fraction[..., 1] if green else 1 - fraction[..., 1])
                          * (fraction[..., 2] if blue else 1 - fraction[..., 2]))
                result += table[bb, gg, rr] * weight[..., None]
    return np.floor(rgb.astype(np.float64) * .3 + result * 255. * .7 + .5).clip(0, 255).astype(np.uint8)


def png_header_ok(path):
    with Path(path).open("rb") as stream:
        header = stream.read(29)
    return (header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR"
            and header[24:26] == bytes((8, 2)))


def run():
    started = time.perf_counter()
    receipt_path = HERE / "run_receipt.json"
    if not receipt_path.is_file():
        raise RuntimeError("Manual render receipt is not complete; no photo audit started")
    control_paths = {"freeze": HERE / "freeze.json", "receipt": receipt_path,
                     "sources": HERE / "source_candidates.json",
                     "parent_sources": PRIOR / "source_candidates.json",
                     "parent_receipt": PRIOR / "run_receipt.json", "parent_freeze": PRIOR / "freeze.json"}
    control_sha = {name: sha(path) for name, path in control_paths.items()}
    frozen = read(control_paths["freeze"])
    receipt, sources = read(receipt_path), read(control_paths["sources"])
    parent_sources = read(control_paths["parent_sources"])
    parent_freeze = read(control_paths["parent_freeze"])
    parent_receipt = read(control_paths["parent_receipt"])
    failures = []
    checks = 0

    def check(condition, label, **details):
        nonlocal checks
        checks += 1
        if not condition:
            failures.append({"check": label, **details})
        return bool(condition)

    rows = sources["photos"]
    by_id = {row["id"]: row for row in rows}
    parent_by_id = {row["id"]: row for row in parent_sources["photos"]}
    parent_records = {row["id"]: row for row in parent_receipt["photos"]}
    records = receipt["photos"]
    check(len(rows) == len(by_id) == 12 and set(by_id) == IDS
          and len({row["raw_sha256"] for row in rows}) == 12, "12 exact unique RAW sources")
    check(len(records) == len({rec["id"] for rec in records}) == 12
          and {rec["id"] for rec in records} == IDS, "12 exact receipt photo IDs")
    check(receipt["photo_count"] == 12 and receipt["native_output_count"] == 144
          and receipt["route_order"] == list(ROUTE_ORDER), "144 outputs/12 ordered routes")
    check(frozen["inference_not_started"] is True and frozen["photo_count"] == 12
          and frozen["technical_version"] == MANUAL_VERSION and frozen["route_order"] == list(ROUTE_ORDER),
          "freeze pre-render manual scope")
    check(receipt["freeze_sha256"] == control_sha["freeze"]
          and receipt["all_frozen_files_unchanged"] is True, "manual receipt freeze binding")
    check(sources["parent_manifest_sha256"] == control_sha["parent_sources"]
          and all(row == parent_by_id.get(row["id"]) for row in rows), "exact frozen parent-source subset")
    check(all(frozen["files"].get(path.relative_to(ROOT).as_posix()) == control_sha[name]
              for name, path in control_paths.items() if name in ("sources", "parent_sources", "parent_receipt", "parent_freeze")),
          "parent/control source evidence frozen")
    check(sha(ROOT / "src/global_tone.py") == EXECUTOR_SHA, "literal unchanged tone executor hash")
    for path in ROOT.glob("src/*.py"):
        check(path.relative_to(ROOT).as_posix() in frozen["files"], "all production Python files protected", path=str(path.relative_to(ROOT)))
    for name in ("technical_manual.py", "test_technical_manual.py", "PROTOCOL.md", "tests.log", "tests.junit.xml", "render_trial.py"):
        check((HERE / name).relative_to(ROOT).as_posix() in frozen["files"], "manual contract/tests/renderer frozen", file=name)
    xml = ET.parse(HERE / "tests.junit.xml").getroot()
    suites = [xml] if xml.tag == "testsuite" else list(xml.iter("testsuite"))
    test_totals = {name: sum(int(suite.get(name, "0")) for suite in suites)
                   for name in ("tests", "failures", "errors", "skipped")}
    check(test_totals == {"tests": 48, "failures": 0, "errors": 0, "skipped": 0},
          "frozen synthetic test XML 48 passes", totals=test_totals)

    # Split files are metadata only. No nonselected RAW or expert bytes are read.
    refs = parent_sources["split_manifests"]
    expected_refs = {"data/processed/splits.json", "data/processed/model_vnext/splits.json",
                     *{path.relative_to(ROOT).as_posix() for path in
                       (ROOT / "artifacts/experiments/model_vnext").glob("*/split_manifest.json")}}
    check(len(refs) == 13 and {ref["path"] for ref in refs} == expected_refs,
          "all13 training split metadata references")
    split_valid = True
    intersection = None
    inherited_paths = {}
    for ref in refs:
        path = local(ROOT, ref["path"])
        actual = sha(path)
        valid = check(actual == ref["sha256"] == parent_freeze["files"].get(ref["path"]),
                      "split SHA inherited from frozen parent", path=ref["path"])
        if ref["path"] in frozen["files"]:
            valid = check(actual == frozen["files"][ref["path"]], "split SHA directly frozen", path=ref["path"]) and valid
        split_valid = valid and split_valid
        inherited_paths[ref["path"]] = ref["sha256"]
        groups = read(path)["splits"]
        train = {value.lower() for value in groups["train"]}
        other = {value.lower() for name, values in groups.items() if name != "train" for value in values}
        split_valid = check(not train.intersection(other), "split train/nontrain disjoint", path=ref["path"]) and split_valid
        intersection = train if intersection is None else intersection & train
    check(len(intersection or []) == parent_sources["strict_train_intersection_count"] == 3318,
          "strict 13-split TRAIN intersection count")
    authorized = {}
    for row in rows:
        raw, base = local(ROOT, row["raw_path"]), local(ROOT, row["path"])
        valid = (split_valid and row["split"] == "train" and row["source_kind"] == "raw_baseline"
                 and row["raw_id"].lower() in intersection and raw.name.lower() == row["raw_id"].lower()
                 and raw.parent == (ROOT / "data/raw/dngs").resolve() and raw.suffix.lower() == ".dng"
                 and base == (CORE / "baselines" / row["id"] / "base.png").resolve())
        if check(valid, "selected RAW TRAIN/root/base mapping", id=row["id"]):
            authorized[row["id"]] = (raw, base)
            inherited_paths[row["raw_path"]] = row["raw_sha256"]
    allowed_raw = {pair[0] for pair in authorized.values()}

    def manifest_hashes(mapping, label):
        result = []
        for name, expected in mapping.items():
            try:
                path = local(ROOT, name)
                if name.startswith("data/") and path.suffix.lower() not in (".json", ".txt", ".md", ".npz") and path not in allowed_raw:
                    check(False, label + " refused nonselected data bytes", path=name)
                    continue
                actual = sha(path)
                ok = check(actual == expected, label + " SHA256", path=name, actual=actual, expected=expected)
                result.append({"path": name, "sha256": actual, "matches": ok})
            except Exception:
                check(False, label + " exception", path=name, traceback=traceback.format_exc())
        return result

    freeze_before = manifest_hashes(frozen["files"], "freeze before")
    inherited_before = manifest_hashes(inherited_paths, "inherited source evidence before")
    asset_manifest = read(HERE / "assets/manifest.json")
    check(asset_manifest == read(PRIOR / "assets/manifest.json"), "LUT manifest parent identity")
    tables, asset_proof = {}, []
    for asset in asset_manifest["assets"]:
        if asset["id"] not in ("kodak_portra_400", "fuji_400h"):
            continue
        path = local(HERE / "assets", asset["local_path"])
        digest = sha(path)
        check(digest == asset["sha256"] == frozen["files"].get(path.relative_to(ROOT).as_posix()),
              "LUT reference exact frozen asset SHA", asset=asset["id"])
        tables[asset["id"]] = load_table(path)
        asset_proof.append({"id": asset["id"], "sha256": digest,
                            "reference_precision": "native uint16 / 65535 in float64"})
    check(set(tables) == {"kodak_portra_400", "fuji_400h"}, "two exact LUT assets available")

    reports = []
    native_count = crop_count = preview_count = reused_count = technical_count = lut_count = 0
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
            check(raw_hash == row["raw_sha256"] and base_hash == row["sha256"], "RAW/base source hashes", id=pid)
            with Image.open(base_path) as image:
                check(image.format == "PNG" and image.mode == "RGB" and image.info.get("srgb") == 0
                      and png_header_ok(base_path), "source baseline native RGB8 sRGB PNG", id=pid)
                source = np.asarray(image).copy()
            size = [source.shape[1], source.shape[0]]
            source_hash = pixel_sha(source)
            prior_rec = parent_records[pid]
            prior_record_path = PRIOR / "results" / pid / "record.json"
            check(read(prior_record_path) == prior_rec, "prior individual/aggregate record identity", id=pid)
            check(read(HERE / "results" / pid / "record.json") == rec, "manual individual/aggregate record identity", id=pid)
            check(rec["source_kind"] == "raw_baseline" and rec["raw_path"] == row["raw_path"]
                  and rec["raw_sha256"] == raw_hash and rec["source_path"] == row["path"]
                  and rec["source_sha256"] == base_hash and rec["size"] == size
                  and rec["decoded_pixel_sha256"] == source_hash == prior_rec["decoded_pixel_sha256"],
                  "manual exact RAW/native-base source identity", id=pid)
            check(rec["manual_only"] is True and rec["technical_version"] == MANUAL_VERSION,
                  "manual-only version metadata", id=pid)
            for key in ("category", "source_path", "source_sha256", "decoded_pixel_sha256", "size", "icc_converted", "roi_box", "roi_reason"):
                check(rec[key] == prior_rec[key], "parent source/ROI field identity", id=pid, field=key)
            check(len(rec["outputs"]) == len({output["route"] for output in rec["outputs"]}) == 12
                  and [output["route"] for output in rec["outputs"]] == list(ROUTE_ORDER), "12 ordered manual routes", id=pid)
            left, top, right, bottom = rec["roi_box"]
            roi = source[top:bottom, left:right]
            check(0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]
                  and roi.shape == (512, 512, 3), "same frozen native512 ROI", id=pid)
            expected_plan = literal_plan(source_hash, size)
            check(canonical(rec["technical_plan"]) == canonical(expected_plan), "complete independently reconstructed fixed manual plan", id=pid)
            expected_crop = literal_manual_crop(roi)
            prior_outputs = {output["route"]: output for output in prior_rec["outputs"]}
            technical_hash = None
            for output in rec["outputs"]:
                route = output["route"]
                output_report = {"route": route}
                report["outputs"].append(output_report)
                try:
                    paths = {}
                    for field, suffix, hash_key in (("native_path", ".png", "file_sha256"),
                                                     ("crop_path", ".crop.png", "crop_file_sha256"),
                                                     ("preview_path", ".preview.jpg", "preview_file_sha256")):
                        if not check(output[field] == f"results/{pid}/{route}{suffix}", "output path scope", id=pid, route=route, field=field):
                            raise ValueError("Unexpected output path")
                        paths[field] = local(HERE, output[field])
                        if hash_key in output:
                            expected_file_hash = output[hash_key]
                        elif route in REUSED and field in ("crop_path", "preview_path"):
                            # Older control records did not store these two
                            # fields. Their exact files are independently bound
                            # by this trial's pre-render freeze, not waived.
                            old_path = local(PRIOR, output[field])
                            expected_file_hash = frozen["files"].get(old_path.relative_to(ROOT).as_posix())
                        else:
                            expected_file_hash = None
                        check(expected_file_hash is not None and sha(paths[field]) == expected_file_hash,
                              "native/crop/preview file SHA256", id=pid, route=route, field=field)
                    with Image.open(paths["native_path"]) as image:
                        check(image.format == "PNG" and image.mode == "RGB" and list(image.size) == size
                              and image.info.get("srgb") == 0 and png_header_ok(paths["native_path"]),
                              "native PNG dimensions/RGB8/sRGB", id=pid, route=route)
                        pixels = np.asarray(image)
                        check(pixels.dtype == np.uint8 and pixels.shape == source.shape, "native decoded dtype/shape", id=pid, route=route)
                        output_hash = pixel_sha(pixels)
                        check(output_hash == output["pixel_sha256"], "native decoded pixel SHA256", id=pid, route=route)
                        endpoint, new_white, bounded = independent_counts(source, pixels)
                        check(endpoint == output["endpoint_counts"], "independent endpoint counts", id=pid, route=route)
                        for flag in ("native_dimensions_verified", "png_exact_roundtrip", "srgb_marker"):
                            check(output.get(flag) is True, "native roundtrip/render flags", id=pid, route=route, flag=flag)
                        with Image.open(paths["crop_path"]) as crop:
                            cropped = np.asarray(crop).copy()
                            check(crop.format == "PNG" and crop.mode == "RGB" and crop.size == (512, 512)
                                  and crop.info.get("srgb") == 0 and png_header_ok(paths["crop_path"])
                                  and np.array_equal(cropped, pixels[top:bottom, left:right]),
                                  "native crop exact pixels/RGB8/sRGB", id=pid, route=route)
                        crop_count += 1
                        meta = output["metadata"]
                        if route in REUSED:
                            old = prior_outputs[route]
                            check(output.get("reused_from_prior_trial") is True
                                  and output["prior_record_sha256"] == sha(prior_record_path), "prior control reuse binding", id=pid, route=route)
                            for field in paths:
                                check(sha(paths[field]) == sha(local(PRIOR, old[field])), "prior control exact bytes", id=pid, route=route, field=field)
                            expected_output = dict(old)
                            expected_output.update(reused_from_prior_trial=True, prior_record_sha256=sha(prior_record_path))
                            check(output == expected_output, "prior control entire output metadata identity", id=pid, route=route)
                            check(output_hash == old["pixel_sha256"], "prior control pixel identity", id=pid, route=route)
                            reused_count += 1
                        else:
                            check(output.get("reused_from_prior_trial") is False, "new manual route generation flag", id=pid, route=route)
                            check(canonical(meta["technical_plan"]) == canonical(expected_plan), "new route exact manual plan binding", id=pid, route=route)
                        if route == "strong_manual":
                            technical_hash = output_hash
                            technical = meta["technical"]
                            exact_crop = bool(np.array_equal(cropped, expected_crop))
                            check(exact_crop, "independent literal strong manual crop exact", id=pid)
                            check(bounded and endpoint["new_black_pixels"] == 0 and endpoint["new_full_pixels"] == 0 and new_white == 0,
                                  "manual full-native 2x gain/no dimming/no new endpoints", id=pid)
                            check(technical["version"] == MANUAL_VERSION and technical["mode"] == MODE
                                  and technical["mode_semantics"] == "explicit_manual_choice" and technical["dose"] == 1.
                                  and technical["strength"] == technical["effective_dose"] == 1.
                                  and technical["max_encoded_rgb_gain"] == 2. and technical["size"] == size
                                  and technical["source_sha256"] == source_hash and technical["output_sha256"] == output_hash
                                  and technical["plan_sha256"] == plan_sha(expected_plan)
                                  and technical["rules_sha256"] == expected_plan["rules_sha256"]
                                  and technical["executor_sha256"] == EXECUTOR_SHA and technical["semantics"] == SEMANTICS
                                  and technical["identity"] is (endpoint["changed_pixels"] == 0) and meta["style_strength"] == 0.,
                                  "manual native receipt plan/rules/executor/source/output binding", id=pid)
                            executor = technical["executor"]
                            check(executor["version"] == "global-tone-v1" and executor["source_sha256"] == source_hash
                                  and executor["working_base_sha256"] == source_hash and executor["output_sha256"] == output_hash
                                  and executor["size"] == size and executor["strength"] == 1. and executor["domain"] == DOMAIN
                                  and executor["row_chunk"] == 128 and executor["new_black_pixel_positions"] == endpoint["new_black_pixels"]
                                  and executor["new_full_pixel_positions"] == endpoint["new_full_pixels"],
                                  "actual tone executor receipt binding", id=pid)
                            output_report["literal_manual_crop_exact"] = exact_crop
                            technical_count += 1
                        if route in ("strong_portra400_70", "strong_fuji400h_70"):
                            asset_id = "fuji_400h" if "fuji" in route else "kodak_portra_400"
                            check(technical_hash is not None and meta["technical_pixel_sha256"] == technical_hash
                                  and meta["technical_strength"] == 1. and meta["style_strength"] == .7
                                  and meta["asset"] == asset_id and meta["composition"] == "source -> explicit manual stronger tone -> LUT70",
                                  "combined LUT exact technical endpoint/strength/asset binding", id=pid, route=route)
                            reference = independent_lut_reference(expected_crop, tables[asset_id])
                            difference = np.abs(cropped.astype(np.int16) - reference.astype(np.int16))
                            check(int(difference.max()) <= 1, "independent float64 LUT crop within one final code", id=pid, route=route, max_abs=int(difference.max()))
                            output_report["independent_lut_reference"] = {
                                "max_abs_code": int(difference.max()), "different_channel_values": int(np.count_nonzero(difference)),
                                "channel_value_count": int(difference.size), "exact": bool(not np.any(difference)),
                                "meaning": "native uint16 table and float64 eight-corner reference versus staged float32; adjacent final-code differences retained"}
                            lut_count += 1
                        if route == "strong_teal_70":
                            composed = meta["compose"]
                            check(technical_hash is not None and composed["technical_base_sha256"] == technical_hash == composed["base_sha256"]
                                  and composed["technical_version"] == MANUAL_VERSION and composed["technical_strength"] == 1.
                                  and composed["style_strength"] == .7 and composed["source_sha256"] == source_hash
                                  and composed["output_sha256"] == output_hash and composed["preset"] == "teal_orange",
                                  "old teal manual-base/source/output binding", id=pid)
                        output_report.update(file_sha256=output["file_sha256"], pixel_sha256=output_hash,
                                             endpoint_counts=endpoint, new_all_white_pixels=new_white,
                                             endpoint_definitions={"new_black_pixels": "new RGB all-zero position",
                                                                   "new_full_pixels": "new any-255 position",
                                                                   "new_all_white_pixels": "new RGB all-255 position"})
                        del pixels, cropped
                    with Image.open(paths["preview_path"]) as preview:
                        width, height = preview.size
                        scale = min(1., 1280 / max(size))
                        profile = preview.info.get("icc_profile")
                        srgb = bool(profile) and "srgb" in ImageCms.getProfileDescription(
                            ImageCms.ImageCmsProfile(io.BytesIO(profile))).lower()
                        check(preview.format == "JPEG" and preview.mode == "RGB" and max(width, height) <= 1280
                              and abs(width - size[0] * scale) <= 1 and abs(height - size[1] * scale) <= 1 and srgb,
                              "preview dimensions/aspect/no upsample/sRGB ICC", id=pid, route=route)
                        preview.load()
                        preview_count += 1
                    native_count += 1
                except Exception:
                    check(False, "output audit exception", id=pid, route=route, traceback=traceback.format_exc())
            for family in ("technical", "warm", "clean_cinema"):
                for kind, suffix in (("overview", ".sheet.jpg"), ("detail", ".detail.jpg")):
                    path = local(HERE, rec["sheets"][family][kind])
                    check(path == (HERE / "results" / pid / (family + suffix)).resolve() and path.is_file(),
                          "family sheet local link exists", id=pid, family=family, kind=kind)
            check(sha(raw_path) == raw_hash == row["raw_sha256"] and sha(base_path) == base_hash == row["sha256"],
                  "RAW/base source unchanged after photo", id=pid)
            report.update(raw_sha256=raw_hash, base_sha256=base_hash, decoded_pixel_sha256=source_hash,
                          manual_plan_sha256=plan_sha(expected_plan), roi_box=rec["roi_box"])
            del source
            print("AUDITED", pid, len(report["outputs"]), flush=True)
        except Exception:
            check(False, "photo audit exception", id=pid, traceback=traceback.format_exc())
    check(native_count == crop_count == preview_count == 144, "all144 native/crop/preview audited",
          native=native_count, crop=crop_count, preview=preview_count)
    check(reused_count == 96 and technical_count == 12 and lut_count == 24, "all96 controls/12 manual/24 LUT crops covered",
          reused=reused_count, technical=technical_count, lut=lut_count)
    freeze_after = manifest_hashes(frozen["files"], "freeze after")
    inherited_after = manifest_hashes(inherited_paths, "inherited source evidence after")
    for name, path in control_paths.items():
        check(sha(path) == control_sha[name], "audit control unchanged", control=name)
    return {
        "status": "passed" if not failures else "failed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "audit_script_sha256": sha(Path(__file__)), "control_sha256": control_sha,
        "scope": "same12 previously viewed RAW TRAIN development inputs; explicit manual trial, not automatic or user-preference acceptance",
        "independence": "No renderer/manual/style/LUT helper imports; literal canonical manual plan and exact crop reconstruction; independent native-uint16 float64 eight-corner LUT crops; source/metadata/full-file/endpoint checks",
        "checks": checks, "photo_count": len(reports), "native_outputs_checked": native_count,
        "crop_outputs_checked": crop_count, "preview_outputs_checked": preview_count,
        "reused_native_outputs_checked": reused_count, "literal_manual_crops_checked": technical_count,
        "independent_lut_reference_crops_checked": lut_count, "freeze_file_count": len(frozen["files"]),
        "freeze_before": freeze_before, "freeze_after": freeze_after,
        "inherited_source_evidence_before": inherited_before, "inherited_source_evidence_after": inherited_after,
        "synthetic_tests": test_totals, "asset_reference_provenance": asset_proof,
        "photos": reports, "failures": failures, "elapsed_seconds": time.perf_counter() - started,
    }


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
