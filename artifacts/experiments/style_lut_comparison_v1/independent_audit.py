"""Read-only, independent audit of the completed native development render.

Run only after run_receipt.json exists. Reads one source and one output at a
time. This module deliberately does not import the renderer or LUT engine.
The only writes are audit JSON receipts; photos and render records are immutable.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
from PIL import Image, __version__ as pillow_version


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXPECTED_PHOTOS = 12
EXPECTED_ROUTES = {
    "original", "old_warm_film_70", "old_clean_film_70", "old_teal_orange_70",
    *{f"{name}_{amount}" for name in (
        "kodak_portra_160", "kodak_portra_400", "fuji_400h",
        "fuji_superia_reala_100", "kodak_kodachrome_64", "fuji_provia_100f",
    ) for amount in (70, 100)},
}


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def pixel_sha(pixels: np.ndarray) -> str:
    digest = hashlib.sha256()
    for y in range(0, pixels.shape[0], 128):
        digest.update(np.ascontiguousarray(pixels[y:y + 128]).tobytes())
    return digest.hexdigest()


def independent_counts(source: np.ndarray, target: np.ndarray) -> dict:
    """Count source-relative endpoint transitions, without renderer helpers."""
    result = {key: 0 for key in (
        "new_black_pixels", "new_full_pixels", "new_zero_channels",
        "new_full_channels", "changed_pixels",
    )}
    for top in range(0, source.shape[0], 96):
        before = source[top:top + 96]
        after = target[top:top + 96]
        source_black = np.count_nonzero(before, axis=2) == 0
        output_black = np.count_nonzero(after, axis=2) == 0
        source_full = np.max(before, axis=2) == 255
        output_full = np.max(after, axis=2) == 255
        result["new_black_pixels"] += int(np.count_nonzero(output_black & ~source_black))
        result["new_full_pixels"] += int(np.count_nonzero(output_full & ~source_full))
        result["new_zero_channels"] += int(np.count_nonzero((after == 0) & (before > 0)))
        result["new_full_channels"] += int(np.count_nonzero((after == 255) & (before < 255)))
        result["changed_pixels"] += int(np.count_nonzero(np.max(after != before, axis=2)))
    result["pixel_count"] = int(source.shape[0] * source.shape[1])
    return result


def contained_path(base: Path, relative: str) -> Path:
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"Path escapes audit scope: {relative}")
    return path


def run() -> dict:
    began = time.perf_counter()
    receipt_path = HERE / "run_receipt.json"
    if not receipt_path.exists():
        raise RuntimeError("Render is incomplete: run_receipt.json does not exist")
    receipt_sha_start = file_sha(receipt_path)
    run_receipt = json.loads(receipt_path.read_text())
    candidates_path = HERE / "source_candidates.json"
    candidates = json.loads(candidates_path.read_text())
    before_path = HERE / "before_source_manifest.json"
    before = json.loads(before_path.read_text())
    freeze_path = HERE / "freeze.json"
    freeze = json.loads(freeze_path.read_text())
    errors = []
    checks = 0

    def verify(condition, label, **details):
        nonlocal checks
        checks += 1
        if not condition:
            errors.append({"check": label, **details})
        return bool(condition)

    runtime = []
    for name, expected in before.items():
        path = contained_path(ROOT, name)
        actual = file_sha(path)
        ok = verify(actual == expected, "before_source_manifest hash", path=name,
                    expected=expected, actual=actual)
        runtime.append({"path": name, "sha256": actual, "matches_before": ok})
    freeze_checks = []
    for name, expected in freeze["files"].items():
        path = contained_path(ROOT, name)
        actual = file_sha(path)
        ok = verify(actual == expected, "frozen file hash", path=name,
                    expected=expected, actual=actual)
        freeze_checks.append({"path": name, "sha256": actual, "matches_freeze": ok})
    verify(file_sha(freeze_path) == run_receipt["freeze_sha256"], "run freeze binding")
    selected = candidates["photos"]
    records = run_receipt["photos"]
    selected_by_id = {item["id"]: item for item in selected}
    verify(len(selected) == len(selected_by_id) == EXPECTED_PHOTOS,
           "unique selected source count", actual=len(selected))
    verify(len(records) == len({item["id"] for item in records}) == EXPECTED_PHOTOS,
           "unique rendered source count", actual=len(records))
    verify({item["id"] for item in records} == set(selected_by_id), "rendered source IDs")
    verify(run_receipt.get("photo_count") == EXPECTED_PHOTOS, "receipt photo_count")
    verify(run_receipt.get("native_output_count") == EXPECTED_PHOTOS * len(EXPECTED_ROUTES),
           "receipt native_output_count")
    manifest_path = contained_path(ROOT, candidates["source_manifest"])
    verify(file_sha(manifest_path) == candidates["source_manifest_sha256"],
           "frozen original manifest hash")
    manifest = json.loads(manifest_path.read_text())
    allowed = {item["id"]: item for item in manifest["photos"]
               if item.get("split") == "development"}
    # Never import a mutated source decoder. Invalid source membership is also a
    # hard stop for that source, before image bytes are opened or decoded.
    decoder_files = {"src/photo_input.py", "src/jpeg_inference.py"}
    decoder_valid = all(item["matches_before"] for item in runtime
                        if item["path"] in decoder_files)
    if not decoder_valid:
        raise RuntimeError("Production decoder changed; refusing to execute changed code")
    sys.path.insert(0, str(ROOT))
    from src.photo_input import decode_photo

    photos = []
    native_checked = 0
    for record in records:
        pid = record["id"]
        photo_report = {"id": pid, "outputs": []}
        photos.append(photo_report)
        selected_row = selected_by_id.get(pid)
        original_row = allowed.get(pid)
        if not verify(selected_row is not None and original_row is not None,
                      "source belongs to selected development", id=pid):
            continue
        membership_ok = (
            selected_row.get("split") == "development"
            and selected_row["path"] == original_row["path"] == record["source_path"]
            and selected_row["sha256"] == original_row["sha256"] == record["source_sha256"]
        )
        if not verify(membership_ok, "source path/hash development membership", id=pid):
            continue
        source_path = contained_path(ROOT, original_row["path"])
        source_sha_before = file_sha(source_path)
        verify(source_sha_before == original_row["sha256"], "original file SHA256", id=pid,
               actual=source_sha_before, expected=original_row["sha256"])
        source, profile = decode_photo(source_path)
        source_pixel_sha = pixel_sha(source)
        size = [int(source.shape[1]), int(source.shape[0])]
        verify(source.dtype == np.uint8 and source.ndim == 3 and source.shape[2] == 3,
               "source RGB uint8", id=pid)
        verify(size == record["size"] == original_row["actual_dimensions_px"],
               "decoded source dimensions", id=pid, actual=size)
        verify(source_pixel_sha == record["decoded_pixel_sha256"],
               "decoded source pixel SHA256", id=pid, actual=source_pixel_sha)
        verify(bool(profile) == bool(record["icc_converted"]), "source profile conversion", id=pid)
        outputs = record["outputs"]
        verify(len(outputs) == len({o["route"] for o in outputs}) == len(EXPECTED_ROUTES),
               "unique output route count", id=pid, actual=len(outputs))
        verify({o["route"] for o in outputs} == EXPECTED_ROUTES,
               "expected route coverage", id=pid)
        photo_report.update({"source_path": str(source_path.relative_to(ROOT)),
                             "source_sha256": source_sha_before,
                             "decoded_pixel_sha256": source_pixel_sha, "size": size})
        for item in outputs:
            route = item["route"]
            output_report = {"route": route}
            photo_report["outputs"].append(output_report)
            try:
                expected_path = f"results/{pid}/{route}.png"
                if not verify(item["native_path"] == expected_path,
                              "native path scope", id=pid, route=route):
                    continue
                path = contained_path(HERE, item["native_path"])
                actual_sha = file_sha(path)
                verify(actual_sha == item["file_sha256"], "native file SHA256",
                       id=pid, route=route, actual=actual_sha)
                with path.open("rb") as stream:
                    header = stream.read(29)
                verify(header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR"
                       and header[24:26] == bytes((8, 2)),
                       "native PNG 8-bit truecolor header", id=pid, route=route)
                with Image.open(path) as image:
                    verify(image.format == "PNG" and image.mode == "RGB",
                           "native PNG RGB mode", id=pid, route=route)
                    verify(list(image.size) == size, "native image dimensions", id=pid, route=route)
                    verify(image.info.get("srgb") == 0, "native sRGB declaration",
                           id=pid, route=route, actual=image.info.get("srgb"))
                    pixels = np.asarray(image)
                    compatible = verify(pixels.dtype == np.uint8 and pixels.shape == source.shape,
                                        "native decoded RGB uint8 shape", id=pid, route=route)
                    actual_pixel_sha = pixel_sha(pixels)
                    verify(actual_pixel_sha == item["pixel_sha256"], "native pixel SHA256",
                           id=pid, route=route, actual=actual_pixel_sha)
                    endpoint = independent_counts(source, pixels) if compatible else None
                    verify(endpoint == item["endpoint_counts"], "source-relative endpoint counts",
                           id=pid, route=route, actual=endpoint, expected=item["endpoint_counts"])
                    if route == "original":
                        verify(actual_pixel_sha == source_pixel_sha, "original route source identity", id=pid)
                    output_report.update({"file_sha256": actual_sha, "pixel_sha256": actual_pixel_sha,
                                          "endpoint_counts": endpoint})
                    del pixels
                native_checked += 1
            except Exception:
                errors.append({"check": "native output audit exception", "id": pid,
                               "route": route, "traceback": traceback.format_exc()})
        verify(file_sha(source_path) == source_sha_before == original_row["sha256"],
               "source hash unchanged after audit", id=pid)
        del source
        gc.collect()
    verify(native_checked == EXPECTED_PHOTOS * len(EXPECTED_ROUTES),
           "audited native output count", actual=native_checked)
    # Catch files changing during the independent pass as well as before it.
    verify(file_sha(receipt_path) == receipt_sha_start, "run receipt unchanged during audit")
    for row in runtime:
        verify(file_sha(ROOT / row["path"]) == before[row["path"]],
               "runtime source unchanged after audit", path=row["path"])
    return {
        "status": "passed" if not errors else "failed", "auditor": "independent_audit.py",
        "audit_script_sha256": file_sha(Path(__file__)),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "12 reused v4 development sources; no held-out image bytes accessed",
        "run_receipt_sha256": receipt_sha_start,
        "before_source_manifest_sha256": file_sha(before_path),
        "source_candidates_sha256": file_sha(candidates_path),
        "freeze_sha256": file_sha(freeze_path),
        "independence": "No renderer/LUT helper imports; counts independently recomputed from decoded PNGs",
        "srgb_verification": "All native files must declare sRGB intent 0, 8-bit truecolor; no color transform performed during PNG audit",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pillow": pillow_version},
        "checks": checks, "photo_count": len(photos), "native_outputs_checked": native_checked,
        "runtime_source_checks": runtime, "freeze_checks": freeze_checks,
        "failures": errors, "photos": photos, "elapsed_seconds": time.perf_counter() - began,
    }


if __name__ == "__main__":
    receipt_sha_start = file_sha(HERE / "run_receipt.json") if (HERE / "run_receipt.json").exists() else None
    try:
        result = run()
    except Exception:
        result = {"status": "failed", "created_utc": datetime.now(timezone.utc).isoformat(),
                  "run_receipt_sha256": receipt_sha_start, "failures": [{"traceback": traceback.format_exc()}]}
    # Keep an immutable receipt for every attempt, including failures and reruns.
    attempts = HERE / "independent_audit_attempts"
    attempts.mkdir(exist_ok=True)
    attempt = attempts / f"audit-{time.time_ns()}.json"
    encoded = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    attempt.write_text(encoded)
    (HERE / "independent_native_audit.json").write_text(encoded)
    print(json.dumps({"status": result["status"], "photos": result.get("photo_count", 0),
                      "native_outputs": result.get("native_outputs_checked", 0),
                      "checks": result.get("checks", 0), "failures": len(result["failures"]),
                      "attempt": str(attempt.relative_to(HERE))}))
    sys.exit(0 if result["status"] == "passed" else 1)
