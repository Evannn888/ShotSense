"""Prepare fixed native RAW baselines only after preparation_freeze.json exists.

Uses the unchanged production develop_dng_outputs once per DNG (one RAW context,
two explicit postprocess calls). No expert parameters, reference pixels, model
inference, additional exposure adjustment, or style processing is performed.
Run with the existing project venv after the parent has frozen all inputs.
"""

from __future__ import annotations

import os

# Set before importing NumPy/rawpy/colour/OpenCV, including in spawned workers.
THREAD_ENV = {
    name: "1" for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
    )
}
os.environ.update(THREAD_ENV)

import argparse
import concurrent.futures
import copy
import datetime
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import re
import sys
import tempfile
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
SOURCE_MANIFEST = HERE / "source_candidates_raw.json"
FREEZE_PATH = HERE / "preparation_freeze.json"
WORKERS = 2
CATEGORIES = {
    "portrait_skin", "indoor_mixedlight", "backlight_highcontrast",
    "landscape_flatlight", "sunset_warmintent", "night_dimintent", "urban_daily",
    "indoor_city", "landscape_plants",
}
BASE_LABEL = "未修 RAW 的固定基础显影"
VERSION = "raw-fixed-baseline-v1"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def write_json_atomic(path, value):
    path = Path(path)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", prefix="." + path.name, suffix=".tmp", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def project_path(value):
    path = Path(str(value))
    resolved = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    if ROOT not in resolved.parents or not resolved.is_file():
        raise ValueError("Not an existing project input file: " + str(value))
    return resolved, resolved.relative_to(ROOT).as_posix()


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def verify_freeze(expected_freeze_sha=None):
    if not FREEZE_PATH.is_file():
        raise RuntimeError("preparation_freeze.json is not ready; no RAW processing is allowed")
    freeze_sha = sha256_file(FREEZE_PATH)
    if expected_freeze_sha and freeze_sha != expected_freeze_sha:
        raise RuntimeError("Preparation freeze manifest itself changed")
    frozen = read_json(FREEZE_PATH)
    files = frozen.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("preparation_freeze.json requires a nonempty root-relative files -> SHA-256 mapping")
    for name, expected in files.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not valid_digest(expected):
            raise ValueError("Invalid preparation freeze entry: " + str(name))
        actual_path, canonical_name = project_path(name)
        if canonical_name != path.as_posix() or sha256_file(actual_path) != expected:
            raise RuntimeError("Frozen file changed: " + name)
    return frozen, freeze_sha


def validate_sources(manifest, frozen, expected_count=None):
    rows = manifest.get("photos")
    if not isinstance(rows, list) or not rows:
        raise ValueError("source_candidates_raw.json requires nonempty photos")
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} RAW photos; found {len(rows)}")
    if isinstance(manifest.get("photo_count"), int) and manifest["photo_count"] != len(rows):
        raise ValueError("Source manifest photo_count disagrees with photos")
    required = {
        Path(__file__).resolve().relative_to(ROOT).as_posix(),
        SOURCE_MANIFEST.relative_to(ROOT).as_posix(),
        "src/color_pipeline.py", "src/photo_engine.py",
    }
    seen_ids, seen_raw_paths, jobs = set(), set(), []
    for source in rows:
        pid = source["id"]
        if not isinstance(pid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,120}", pid):
            raise ValueError("Invalid baseline photo ID: " + str(pid))
        if pid in seen_ids:
            raise ValueError("Duplicate RAW photo ID: " + pid)
        seen_ids.add(pid)
        if source.get("category") not in CATEGORIES:
            raise ValueError("Unknown gallery scene category for " + pid)
        raw_path, raw_name = project_path(source.get("raw_path") or source["path"])
        raw_sha = source.get("raw_sha256") or source.get("sha256")
        if raw_path.suffix.lower() != ".dng" or not valid_digest(raw_sha):
            raise ValueError("Expected a DNG path and SHA-256 for " + pid)
        if raw_name in seen_raw_paths:
            raise ValueError("Same DNG appears more than once: " + raw_name)
        seen_raw_paths.add(raw_name)
        if frozen["files"].get(raw_name) != raw_sha:
            raise RuntimeError("RAW hash is absent from/mismatched with preparation freeze: " + pid)
        required.add(raw_name)
        jobs.append({"source": source, "raw_path": raw_name, "raw_sha256": raw_sha})
    missing = required - set(frozen["files"])
    if missing:
        raise RuntimeError("Preparation freeze omits required inputs: " + ", ".join(sorted(missing)))
    return jobs


def production_config():
    from src.color_pipeline import PIPELINE_CONFIG
    return json.loads(json.dumps(PIPELINE_CONFIG, allow_nan=False))


def pixel_sha256(pixels, np):
    return hashlib.sha256(memoryview(np.ascontiguousarray(pixels))).hexdigest()


def verify_saved_baseline(record, job, config, code_hashes):
    """Reuse completed records only after file, pixel, profile and input checks."""
    import numpy as np
    from PIL import Image

    pid = job["source"]["id"]
    for key, expected in {
        "status": "complete", "version": VERSION, "id": pid,
        "raw_path": job["raw_path"], "raw_sha256": job["raw_sha256"],
        "PIPELINE_CONFIG": config, "pipeline_config_sha256": json_hash(config),
        "production_code_sha256": code_hashes,
    }.items():
        if record.get(key) != expected:
            raise RuntimeError(f"Saved baseline metadata mismatch: {pid}: {key}")
    if not valid_digest(record.get("prophoto16_pixel_sha256")):
        raise RuntimeError("Saved baseline lacks linear-ProPhoto pixel hash: " + pid)
    for key, hash_key, expected_name in (
        ("base_path", "base_sha256", "base.png"),
        ("preview_path", "preview_sha256", "base.preview.jpg"),
    ):
        expected_path = (Path("baselines") / pid / expected_name).as_posix()
        if record.get(key) != expected_path or sha256_file(HERE / expected_path) != record.get(hash_key):
            raise RuntimeError("Saved baseline file changed: " + expected_path)
    with Image.open(HERE / record["base_path"]) as decoded:
        if decoded.format != "PNG" or decoded.mode != "RGB" or list(decoded.size) != record["size"] or decoded.info.get("srgb") != 0:
            raise RuntimeError("Saved PNG geometry/profile mismatch: " + pid)
        if pixel_sha256(np.asarray(decoded), np) != record.get("srgb8_pixel_sha256"):
            raise RuntimeError("Saved PNG pixel hash mismatch: " + pid)
    with Image.open(HERE / record["preview_path"]) as preview:
        if preview.format != "JPEG" or preview.mode != "RGB" or list(preview.size) != record["preview_size"] or not preview.info.get("icc_profile"):
            raise RuntimeError("Saved preview geometry/profile mismatch: " + pid)
        if max(preview.size) > 1280 or preview.width > record["size"][0] or preview.height > record["size"][1]:
            raise RuntimeError("Saved preview is unexpectedly resized: " + pid)
    if sha256_file(ROOT / job["raw_path"]) != job["raw_sha256"]:
        raise RuntimeError("RAW changed during baseline reuse: " + pid)


def prepare_one(job):
    import numpy as np
    from PIL import Image, ImageCms
    from src.color_pipeline import develop_dng_outputs
    from src.photo_engine import encode_png

    started = time.perf_counter()
    source, config, code_hashes = job["source"], job["PIPELINE_CONFIG"], job["production_code_sha256"]
    pid, raw_path, expected_raw_sha = source["id"], ROOT / job["raw_path"], job["raw_sha256"]
    if production_config() != config:
        raise RuntimeError("Worker pipeline configuration disagrees with parent: " + pid)
    if sha256_file(raw_path) != expected_raw_sha:
        raise RuntimeError("RAW hash changed before development: " + pid)
    target = HERE / "baselines" / pid
    record_path = target / "record.json"
    if record_path.is_file():
        record = read_json(record_path)
        verify_saved_baseline(record, job, config, code_hashes)
        return {"record": record, "record_sha256": sha256_file(record_path), "reused": True}
    if target.exists():
        raise RuntimeError("Incomplete baseline folder exists; refusing to overwrite: " + str(target))
    staging = Path(tempfile.mkdtemp(prefix="." + pid + ".preparing-", dir=HERE / "baselines"))
    try:
        developed_at = time.perf_counter()
        # Exactly one production call: its unchanged implementation owns one
        # rawpy.imread context and the two explicit, matching developments.
        linear, srgb = develop_dng_outputs(str(raw_path))
        develop_seconds = time.perf_counter() - developed_at
        if linear.dtype != np.uint16 or srgb.dtype != np.uint8 or linear.shape != srgb.shape or srgb.ndim != 3 or srgb.shape[-1] != 3:
            raise RuntimeError("Unexpected dual-development shape or bit depth: " + pid)
        linear_shape = list(linear.shape)
        linear_dtype = linear.dtype.str
        linear_sha = pixel_sha256(linear, np)
        del linear
        srgb_sha = pixel_sha256(srgb, np)
        height, width = srgb.shape[:2]
        encoded_at = time.perf_counter()
        encoded = encode_png(srgb)
        with Image.open(io.BytesIO(encoded)) as decoded:
            if decoded.format != "PNG" or decoded.mode != "RGB" or decoded.size != (width, height) or decoded.info.get("srgb") != 0:
                raise RuntimeError("PNG geometry/profile roundtrip failed: " + pid)
            if not np.array_equal(np.asarray(decoded), srgb):
                raise RuntimeError("PNG pixel roundtrip is not exact: " + pid)
        (staging / "base.png").write_bytes(encoded)
        base_sha = hashlib.sha256(encoded).hexdigest()
        del encoded
        png_seconds = time.perf_counter() - encoded_at
        preview_at = time.perf_counter()
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        preview = Image.fromarray(srgb)
        preview.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        preview_size = list(preview.size)
        preview.save(staging / "base.preview.jpg", quality=95, subsampling=0, icc_profile=icc)
        del preview
        with Image.open(staging / "base.preview.jpg") as verified:
            if verified.mode != "RGB" or list(verified.size) != preview_size or verified.info.get("icc_profile") != icc:
                raise RuntimeError("Preview profile/geometry verification failed: " + pid)
        preview_seconds = time.perf_counter() - preview_at
        if sha256_file(raw_path) != expected_raw_sha or pixel_sha256(srgb, np) != srgb_sha:
            raise RuntimeError("RAW source or developed sRGB pixels changed during preparation: " + pid)
        record = {
            "status": "complete", "version": VERSION, "id": pid,
            "category": source["category"], "split": source.get("split"), "camera": source.get("camera"),
            "raw_path": job["raw_path"], "raw_sha256": expected_raw_sha,
            "base_path": (Path("baselines") / pid / "base.png").as_posix(),
            "base_sha256": base_sha,
            "preview_path": (Path("baselines") / pid / "base.preview.jpg").as_posix(),
            "preview_sha256": sha256_file(staging / "base.preview.jpg"),
            "preview_size": preview_size, "preview_icc_sha256": hashlib.sha256(icc).hexdigest(),
            "preview_encoding": {"max_edge": 1280, "quality": 95, "subsampling": 0, "resampling": "LANCZOS", "profile": "sRGB ICC", "upsample": False},
            "prophoto16_pixel_sha256": linear_sha, "prophoto16_shape": linear_shape,
            "prophoto16_dtype": linear_dtype, "prophoto16_saved": False,
            "srgb8_pixel_sha256": srgb_sha, "srgb8_shape": list(srgb.shape), "srgb8_dtype": srgb.dtype.str,
            "size": [width, height], "pixel_hash_order": "C-contiguous array bytes; dtype endianness recorded",
            "PIPELINE_CONFIG": config, "pipeline_config_sha256": json_hash(config),
            "pipeline_version": config["version"], "production_code_sha256": code_hashes,
            "preparation_freeze_sha256": job["preparation_freeze_sha256"],
            "raw_source_unchanged": True, "png_exact_roundtrip": True, "srgb_marker": True,
            "production_develop_calls": 1,
            "development_contract": "Production helper: one rawpy context, linear ProPhoto16 and display-sRGB8 postprocess; same camera WB and geometry, no expert WB/parameters/reference pixels",
            "camera_wb_validation": "Production helper rejects absent/invalid camera WB; no fallback, no extra rawpy context",
            "source_kind": "raw_baseline", "base_label": BASE_LABEL,
            "timing": {"develop_seconds": develop_seconds, "png_encode_verify_seconds": png_seconds,
                       "preview_encode_verify_seconds": preview_seconds, "total_seconds": time.perf_counter() - started},
            "thread_environment": THREAD_ENV,
        }
        del srgb
        write_json_atomic(staging / "record.json", record)
        # Promote a complete directory in one operation. Failed staging evidence
        # remains separate, and no successful baseline is ever overwritten.
        if target.exists():
            raise RuntimeError("Baseline target appeared during processing; refusing overwrite: " + pid)
        os.rename(staging, target)
        return {"record": record, "record_sha256": sha256_file(record_path), "reused": False}
    except Exception as error:
        if staging.exists():
            write_json_atomic(staging / "failure.json", {"id": pid, "error": repr(error), "traceback": traceback.format_exc()})
        raise


def derived_manifest(raw_manifest, results, source_sha, freeze_sha):
    by_id = {item["record"]["id"]: item["record"] for item in results}
    manifest = copy.deepcopy(raw_manifest)
    rows = []
    for source in raw_manifest["photos"]:
        record = by_id[source["id"]]
        row = copy.deepcopy(source)
        base = HERE / record["base_path"]
        if "source_dimensions_px" in row:
            row["raw_source_dimensions_px"] = row["source_dimensions_px"]
        row.update({
            "path": base.relative_to(ROOT).as_posix(), "absolute_path": str(base),
            "sha256": record["base_sha256"], "bytes": base.stat().st_size,
            "raw_path": record["raw_path"], "raw_sha256": record["raw_sha256"],
            "source_dimensions_px": record["size"], "actual_dimensions_px": record["size"],
            "decoded_dimensions_px": record["size"],
            "source_kind": "raw_baseline", "base_label": BASE_LABEL,
            "source_variant": "Fixed production LibRaw development from the DNG: camera WB, no auto-brightening, native geometry, display sRGB8; no expert edits or style",
            "baseline_record_path": (base.parent / "record.json").relative_to(ROOT).as_posix(),
            "baseline_srgb8_pixel_sha256": record["srgb8_pixel_sha256"],
            "baseline_prophoto16_pixel_sha256": record["prophoto16_pixel_sha256"],
        })
        rows.append(row)
    manifest.update({
        "status": "fixed_raw_baselines_ready", "photo_count": len(rows), "photos": rows,
        "source_manifest": SOURCE_MANIFEST.relative_to(ROOT).as_posix(),
        "source_manifest_sha256": source_sha,
        "preparation_freeze_sha256": freeze_sha,
        "baseline_semantics": "RAW is developed with fixed physical/display settings; this is a controlled starting point, not literally unprocessed sensor data or a guaranteed aesthetically neutral rendering.",
    })
    return manifest


def run(expected_count=None):
    started = time.perf_counter()
    frozen, freeze_sha = verify_freeze()
    raw_manifest_sha = sha256_file(SOURCE_MANIFEST)
    raw_manifest = read_json(SOURCE_MANIFEST)
    jobs = validate_sources(raw_manifest, frozen, expected_count)
    config = production_config()
    code_names = (Path(__file__).resolve().relative_to(ROOT).as_posix(), "src/color_pipeline.py", "src/photo_engine.py")
    code_hashes = {name: frozen["files"][name] for name in code_names}
    for job in jobs:
        job.update({"PIPELINE_CONFIG": config, "production_code_sha256": code_hashes, "preparation_freeze_sha256": freeze_sha})
    (HERE / "baselines").mkdir(exist_ok=True)
    successful, errors = {}, []
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS, mp_context=context) as pool:
        futures = {pool.submit(prepare_one, job): job["source"]["id"] for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            pid = futures[future]
            try:
                item = future.result()
                successful[pid] = item
                record = item["record"]
                print(("REUSE" if item["reused"] else "DONE"), pid, *record["size"], flush=True)
            except Exception as error:
                errors.append({"id": pid, "error": repr(error), "traceback": traceback.format_exc()})
                print("FAILED", pid, repr(error), file=sys.stderr, flush=True)
    all_unchanged = False
    try:
        verify_freeze(expected_freeze_sha=freeze_sha)
        all_unchanged = True
    except Exception as error:
        errors.append({"stage": "end_freeze_verification", "error": repr(error), "traceback": traceback.format_exc()})
    ordered = [successful[job["source"]["id"]] for job in jobs if job["source"]["id"] in successful]
    if len(ordered) != len(jobs) and not errors:
        errors.append({"stage": "count_validation", "error": "Completed baseline count disagrees with source manifest"})
    receipt = {
        "status": "complete" if not errors and all_unchanged else "failed",
        "version": VERSION, "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scope": "fixed RAW development only; no experts/models/style inference",
        "expected_photo_count": len(jobs), "photo_count": len(ordered),
        "developed_count": sum(not item["reused"] for item in ordered),
        "reused_count": sum(item["reused"] for item in ordered),
        "workers": WORKERS, "multiprocessing_start_method": "spawn", "thread_environment": THREAD_ENV,
        "source_manifest_sha256": raw_manifest_sha, "preparation_freeze_sha256": freeze_sha,
        "all_frozen_files_unchanged": all_unchanged, "PIPELINE_CONFIG": config,
        "elapsed_seconds": time.perf_counter() - started, "errors": errors,
        "photos": [{**item["record"], "record_path": (Path("baselines") / item["record"]["id"] / "record.json").as_posix(),
                    "record_sha256": item["record_sha256"], "reused_this_run": item["reused"]} for item in ordered],
    }
    if receipt["status"] == "complete":
        manifest = derived_manifest(raw_manifest, ordered, raw_manifest_sha, freeze_sha)
        if len(manifest["photos"]) != len(jobs):
            raise RuntimeError("Derived source manifest count mismatch")
        write_json_atomic(HERE / "source_candidates.json", manifest)
        receipt["derived_source_manifest_sha256"] = sha256_file(HERE / "source_candidates.json")
    write_json_atomic(HERE / "baseline_receipt.json", receipt)
    if errors:
        raise RuntimeError(f"RAW baseline preparation failed: {len(errors)} errors; inspect baseline_receipt.json")
    print("BASELINES READY", len(ordered), "photos; frozen inputs unchanged", flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-count", type=int, help="Require this RAW photo count; otherwise use the manifest count")
    args = parser.parse_args()
    run(args.expect_count)
