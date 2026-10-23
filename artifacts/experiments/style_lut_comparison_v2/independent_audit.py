"""Read-only independent audit of the expanded development-only comparison.

No renderer, LUT, production decoder, or style helpers are imported. Metadata
establishes development membership before any source photo bytes are read.
The only writes are retained audit attempt receipts and the latest audit JSON.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
from PIL import Image, ImageCms, ImageOps, __version__ as pillow_version


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V1 = HERE.with_name("style_lut_comparison_v1")
V4_MANIFEST = "artifacts/experiments/color_lighting_v4_fresh/acquisition/frozen_manifest.json"
HISTORY_MANIFESTS = (
    "artifacts/experiments/scene_analysis_public_v1/inputs.json",
    "artifacts/experiments/white_balance_v2/fresh_inputs.json",
    "artifacts/experiments/quality_stage_v2/fresh_inputs.json",
    "artifacts/experiments/quality_stage_v2/second_inputs.json",
)
HISTORY_PROTOCOL = "artifacts/experiments/quality_stage_v2/PROTOCOL.md"
LUT_IDS = (
    "kodak_portra_160", "kodak_portra_400", "fuji_400h",
    "fuji_superia_reala_100", "kodak_kodachrome_64", "fuji_provia_100f",
)
EXPECTED_ROUTES = {
    "original", "old_warm_film_70", "old_clean_film_70", "old_teal_orange_70",
    *{f"{name}_{amount}" for name in LUT_IDS for amount in (70, 100)},
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def pixel_sha(pixels):
    digest = hashlib.sha256()
    for y in range(0, pixels.shape[0], 128):
        digest.update(np.ascontiguousarray(pixels[y:y + 128]).tobytes())
    return digest.hexdigest()


def contained_path(base, relative):
    path = (base / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(base.resolve()):
        raise ValueError("Path escapes audit scope: " + str(relative))
    return path


def normalize_historical_path(value):
    """Resolve historical Mac metadata symbolically; never open that path."""
    path = Path(value)
    if not path.is_absolute():
        return contained_path(ROOT, value).relative_to(ROOT).as_posix()
    if path.is_relative_to(ROOT):
        return path.relative_to(ROOT).as_posix()
    marker = "/ShotSense/"
    if marker in value:
        suffix = value.split(marker, 1)[1]
        return contained_path(ROOT, suffix).relative_to(ROOT).as_posix()
    raise ValueError("Unknown historical absolute path: " + value)


def decode_source_independently(path):
    """Pillow orientation + explicit ICC→sRGB, without importing production code."""
    with Image.open(path) as image:
        expected = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}[path.suffix.lower()]
        if image.format != expected or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Source format/animation is not the approved photo contract")
        if not 0 < image.width * image.height <= 64_000_000:
            raise ValueError("Source exceeds native size contract")
        profile = image.info.get("icc_profile")
        oriented = ImageOps.exif_transpose(image)
        if "A" in oriented.getbands() or "transparency" in image.info:
            rgba = oriented.convert("RGBA")
            if rgba.getchannel("A").getextrema() != (255, 255):
                raise ValueError("Source is not opaque")
            oriented = rgba.convert("RGB")
        if profile:
            oriented = ImageCms.profileToProfile(
                oriented, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                ImageCms.createProfile("sRGB"), outputMode="RGB",
            )
        else:
            oriented = oriented.convert("RGB")
        return np.asarray(oriented, dtype=np.uint8).copy(), bool(profile)


def independent_counts(source, target):
    """Independent source-relative endpoint counts; no quality interpretation."""
    result = dict.fromkeys(("new_black_pixels", "new_full_pixels", "new_zero_channels",
                            "new_full_channels", "changed_pixels"), 0)
    for top in range(0, len(source), 96):
        before, after = source[top:top + 96], target[top:top + 96]
        was_black = np.count_nonzero(before, axis=2) == 0
        now_black = np.count_nonzero(after, axis=2) == 0
        was_full = np.max(before, axis=2) == 255
        now_full = np.max(after, axis=2) == 255
        result["new_black_pixels"] += int(np.count_nonzero(now_black & ~was_black))
        result["new_full_pixels"] += int(np.count_nonzero(now_full & ~was_full))
        result["new_zero_channels"] += int(np.count_nonzero((after == 0) & (before > 0)))
        result["new_full_channels"] += int(np.count_nonzero((after == 255) & (before < 255)))
        result["changed_pixels"] += int(np.count_nonzero(np.max(after != before, axis=2)))
    result["pixel_count"] = int(source.shape[0] * source.shape[1])
    return result


def run():
    began = time.perf_counter()
    receipt_path = HERE / "run_receipt.json"
    if not receipt_path.is_file():
        raise RuntimeError("Render is incomplete: run_receipt.json does not exist")
    control_paths = {
        "run_receipt": receipt_path, "source_candidates": HERE / "source_candidates.json",
        "freeze": HERE / "freeze.json", "before_source_manifest": HERE / "before_source_manifest.json",
        "v1_preserved_files": HERE / "v1_preserved_files.json",
        "v1_run_receipt": V1 / "run_receipt.json",
    }
    controls = {key: file_sha(path) for key, path in control_paths.items()}
    receipt = read_json(receipt_path)
    candidates = read_json(control_paths["source_candidates"])
    freeze = read_json(control_paths["freeze"])
    before = read_json(control_paths["before_source_manifest"])
    preserved = read_json(control_paths["v1_preserved_files"])
    v1_receipt = read_json(control_paths["v1_run_receipt"])
    errors = []
    checks = 0

    def verify(condition, label, **details):
        nonlocal checks
        checks += 1
        if not condition:
            errors.append({"check": label, **details})
        return bool(condition)

    # Read metadata only, including heldout IDs/paths/hashes to deny membership.
    v4 = read_json(ROOT / V4_MANIFEST)
    v4_development = {row["id"]: row for row in v4["photos"] if row.get("split") == "development"}
    denied_rows = [row for row in v4["photos"] if row.get("split") != "development"]
    forbidden_paths = {normalize_historical_path(row["path"]) for row in denied_rows}
    forbidden_sha = {row["sha256"] for row in denied_rows}
    forbidden_ids = {row["id"] for row in denied_rows}
    history = {}
    evidence_hashes = {V4_MANIFEST: file_sha(ROOT / V4_MANIFEST)}
    for name in HISTORY_MANIFESTS:
        evidence_hashes[name] = file_sha(ROOT / name)
        for row in read_json(ROOT / name):
            path_value = row.get("downloaded_path", row.get("path"))
            digest = row.get("downloaded_sha256", row.get("sha256"))
            if not path_value or not digest:
                continue
            key = (normalize_historical_path(path_value), digest)
            history.setdefault(key, []).append({"manifest": name, "id": row["id"]})
    protocol = (ROOT / HISTORY_PROTOCOL).read_text(encoding="utf-8")
    evidence_hashes[HISTORY_PROTOCOL] = file_sha(ROOT / HISTORY_PROTOCOL)
    history_development = (
        "Quality stage v2 — development" in protocol
        and "all older user/FiveK images are development only" in protocol
    )
    verify(history_development, "historical development protocol evidence")
    selected = candidates["photos"]
    records = receipt["photos"]
    count = len(selected)
    selected_by_id = {row["id"]: row for row in selected}
    verify(34 <= count <= 36, "expanded selection expected range", actual=count)
    verify(len(selected_by_id) == count, "unique selected source IDs")
    verify(len({row["sha256"] for row in selected}) == count, "distinct selected source SHA256")
    verify(len(records) == len({row["id"] for row in records}) == count, "unique render source count")
    verify({row["id"] for row in records} == set(selected_by_id), "selected/rendered source IDs")
    verify(receipt["photo_count"] == count, "receipt photo_count")
    verify(receipt["native_output_count"] == count * 16, "receipt native_output_count")
    verify(receipt.get("all_frozen_files_unchanged") is True, "receipt freeze status")

    # Reject failed membership before hashing or decoding a source image.
    authorized = {}
    membership_reports = []
    for row in selected:
        pid = row["id"]
        path_name = normalize_historical_path(row["path"])
        allowed_split = row.get("split") in ("development", "historical_development")
        denied = pid in forbidden_ids or path_name in forbidden_paths or row["sha256"] in forbidden_sha
        if not verify(allowed_split and not denied, "source is not heldout", id=pid):
            continue
        base = v4_development.get(pid)
        if base:
            matched = path_name == base["path"] and row["sha256"] == base["sha256"]
            proof = [{"manifest": V4_MANIFEST, "id": pid}]
        else:
            proof = history.get((path_name, row["sha256"]), [])
            historic_id = row.get("historical_identity")
            matched = (
                history_development and bool(proof)
                and pid.startswith("history-")
                and historic_id is not None
                and any(item["id"] == historic_id for item in proof)
                and bool(row.get("original_split_evidence"))
            )
        if not verify(matched, "independent development source path/hash membership", id=pid):
            continue
        authorized[pid] = (path_name, row["sha256"])
        membership_reports.append({"id": pid, "path": path_name, "sha256": row["sha256"], "evidence": proof})
    verify(len(authorized) == count, "all sources independently authorized")
    approved_source_paths = {path for path, _ in authorized.values()}

    def check_manifest(entries, kind, base=ROOT):
        rows = []
        for name, expected in entries.items():
            path = contained_path(base, name)
            relative = path.relative_to(ROOT).as_posix()
            # A malformed freeze must not make the auditor hash heldout photos.
            if relative.startswith("data/") and relative not in approved_source_paths:
                verify(False, kind + " refused unapproved photo path", path=relative)
                continue
            try:
                actual = file_sha(path)
                ok = verify(actual == expected, kind + " SHA256", path=relative, expected=expected, actual=actual)
                rows.append({"path": relative, "sha256": actual, "matches": ok})
            except Exception:
                verify(False, kind + " file exception", path=relative, traceback=traceback.format_exc())
        return rows

    runtime_checks = check_manifest(before, "before source")
    preserved_checks = check_manifest(preserved, "v1 preserved file")
    freeze_checks = check_manifest(freeze["files"], "frozen file")
    verify(controls["freeze"] == receipt["freeze_sha256"], "run freeze binding")
    # Bind historical membership evidence, not just selected-photo assertions.
    for name, digest in evidence_hashes.items():
        verify(freeze["files"].get(name) == digest, "source membership evidence frozen", path=name)
    for name in ("source_candidates.json", "before_source_manifest.json", "v1_preserved_files.json", "assets/manifest.json", "PROTOCOL.zh-CN.md"):
        full = (HERE / name).relative_to(ROOT).as_posix()
        verify(freeze["files"].get(full) == file_sha(HERE / name), "audit control frozen", path=full)
    if "source_manifest" in candidates:
        name = candidates["source_manifest"]
        verify(file_sha(contained_path(ROOT, name)) == candidates["source_manifest_sha256"], "candidate source manifest binding")

    # Asset bytes and pinned v1 table identities must remain exactly the same.
    asset_manifest = read_json(HERE / "assets/manifest.json")
    v1_assets = read_json(V1 / "assets/manifest.json")
    assets_by_id = {row["id"]: row for row in asset_manifest["assets"]}
    v1_assets_by_id = {row["id"]: row for row in v1_assets["assets"]}
    verify(set(assets_by_id) == set(LUT_IDS), "six unchanged LUT IDs")
    verify(asset_manifest["pinned_commit"] == v1_assets["pinned_commit"], "same pinned LUT commit")
    for aid, asset in assets_by_id.items():
        actual = file_sha(contained_path(HERE / "assets", asset["local_path"]))
        verify(actual == asset["sha256"] == v1_assets_by_id[aid]["sha256"], "LUT byte identity", asset=aid)
    v1_by_id = {row["id"]: row for row in v1_receipt["photos"]}
    verify(set(v1_by_id).issubset(selected_by_id), "all v1 photographs retained")
    native_checked = 0
    crop_checked = 0
    preview_checked = 0
    v1_native_checked = 0
    reused = 0
    photos_report = []
    for record in records:
        pid = record["id"]
        report = {"id": pid, "outputs": []}
        photos_report.append(report)
        if pid not in authorized:
            continue
        row = selected_by_id[pid]
        source_name, digest = authorized[pid]
        source_path = contained_path(ROOT, source_name)
        try:
            if not verify(record["source_path"] == source_name and record["source_sha256"] == digest,
                          "record source identity", id=pid):
                continue
            actual_source_sha = file_sha(source_path)
            if not verify(actual_source_sha == digest, "source file SHA256", id=pid, actual=actual_source_sha):
                continue
            source, profile = decode_source_independently(source_path)
            source_pixel_sha = pixel_sha(source)
            size = [int(source.shape[1]), int(source.shape[0])]
            verify(source.dtype == np.uint8 and source.shape[2] == 3, "source RGB uint8", id=pid)
            expected_size = row.get("decoded_dimensions_px", row.get("actual_dimensions_px"))
            verify(size == record["size"] == expected_size, "independent source decoded dimensions", id=pid, actual=size, expected=expected_size)
            verify(source_pixel_sha == record["decoded_pixel_sha256"], "independent source pixel SHA256", id=pid)
            verify(bool(profile) == bool(record["icc_converted"]), "source ICC conversion", id=pid)
            record_path = HERE / "results" / pid / "record.json"
            verify(read_json(record_path) == record, "per-photo record equals run receipt", id=pid)
            outputs = record["outputs"]
            verify(len(outputs) == len({x["route"] for x in outputs}) == 16, "unique route count", id=pid)
            verify({x["route"] for x in outputs} == EXPECTED_ROUTES, "16 exact unchanged routes", id=pid)
            box = record["roi_box"]
            roi_valid = len(box) == 4 and all(isinstance(x, int) for x in box)
            if roi_valid:
                left, top, right, bottom = box
                roi_valid = 0 <= left < right <= size[0] and 0 <= top < bottom <= size[1] and right-left == bottom-top == 512
            verify(roi_valid, "valid native 512 crop box", id=pid, box=box)
            if "roi_center" in row:
                cx, cy = row["roi_center"]
                x = max(0, min(size[0]-512, round(size[0]*cx)-256))
                y = max(0, min(size[1]-512, round(size[1]*cy)-256))
                verify(box == [x,y,x+512,y+512], "source-predeclared crop coordinates", id=pid)
            old = v1_by_id.get(pid)
            is_reuse = record.get("v1_byte_reuse") is True
            verify(is_reuse == (old is not None), "v1 reuse flag membership", id=pid)
            if old:
                reused += 1
                verify(record.get("v1_record_sha256") == file_sha(V1 / "results" / pid / "record.json"), "v1 record SHA256 binding", id=pid)
                verify(record["outputs"] == old["outputs"] and record["sheets"] == old["sheets"], "v1 reuse output metadata identity", id=pid)
            report.update({"source_path": source_name, "source_sha256": digest, "decoded_pixel_sha256": source_pixel_sha, "size": size, "v1_byte_reuse": is_reuse})
            for item in outputs:
                route = item["route"]
                output_report = {"route": route}
                report["outputs"].append(output_report)
                try:
                    paths = {}
                    for key, suffix in (("native_path", ".png"), ("preview_path", ".preview.jpg"), ("crop_path", ".crop.png")):
                        expected = f"results/{pid}/{route}{suffix}"
                        if not verify(item[key] == expected, "output path scope", id=pid, route=route, key=key):
                            raise ValueError("Unexpected output path")
                        paths[key] = contained_path(HERE, item[key])
                    native = paths["native_path"]
                    actual_sha = file_sha(native)
                    verify(actual_sha == item["file_sha256"], "native file SHA256", id=pid, route=route)
                    header = native.open("rb").read(29)
                    verify(header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR" and header[24:26] == bytes((8,2)), "native PNG truecolor8 header", id=pid, route=route)
                    with Image.open(native) as image:
                        verify(image.format == "PNG" and image.mode == "RGB", "native PNG RGB", id=pid, route=route)
                        verify(list(image.size) == size, "native dimensions", id=pid, route=route)
                        verify(image.info.get("srgb") == 0, "native sRGB intent0", id=pid, route=route)
                        pixels = np.asarray(image)
                        shape_ok = verify(pixels.dtype == np.uint8 and pixels.shape == source.shape, "native uint8 shape", id=pid, route=route)
                        actual_pixel_sha = pixel_sha(pixels)
                        verify(actual_pixel_sha == item["pixel_sha256"], "native decoded pixel SHA256", id=pid, route=route)
                        endpoints = independent_counts(source, pixels) if shape_ok else None
                        verify(endpoints == item["endpoint_counts"], "independent endpoint counts", id=pid, route=route, actual=endpoints, expected=item["endpoint_counts"])
                        for flag in ("native_dimensions_verified", "png_exact_roundtrip", "srgb_marker"):
                            verify(item.get(flag) is True, "render roundtrip metadata flag", id=pid, route=route, flag=flag)
                        metadata = item["metadata"]
                        if route == "original":
                            verify(actual_pixel_sha == source_pixel_sha and metadata.get("type") == "source", "original source exact identity", id=pid)
                        elif route.startswith("old_"):
                            verify(metadata.get("preset") == route[4:-3] and metadata.get("style_strength") == .7 and metadata.get("technical_strength") == 0., "old style fixed preset/dose", id=pid, route=route)
                            verify(metadata.get("source_sha256") == source_pixel_sha and metadata.get("base_sha256") == source_pixel_sha and metadata.get("output_sha256") == actual_pixel_sha and metadata.get("source_size") == size, "old style pixel provenance", id=pid, route=route)
                        else:
                            aid, amount = route.rsplit("_",1)
                            verify(metadata.get("asset") == aid and metadata.get("strength") == int(amount)/100 and metadata.get("technical_strength") == 0. and metadata.get("interpolation") == "trilinear", "LUT fixed asset/dose/domain metadata", id=pid, route=route)
                        if roi_valid:
                            with Image.open(paths["crop_path"]) as crop:
                                verify(crop.format == "PNG" and crop.mode == "RGB" and crop.size == (512,512) and crop.info.get("srgb") == 0, "native crop format/size/sRGB", id=pid, route=route)
                                cropped = np.asarray(crop)
                                verify(np.array_equal(cropped, pixels[top:bottom,left:right]), "crop exact native ROI pixels", id=pid, route=route)
                                output_report["crop_pixel_sha256"] = pixel_sha(cropped)
                                crop_checked += 1
                        output_report.update({"file_sha256": actual_sha, "pixel_sha256": actual_pixel_sha, "endpoint_counts": endpoints})
                        del pixels
                    with Image.open(paths["preview_path"]) as preview:
                        width, height = preview.size
                        factor = min(1.,1280/max(size))
                        close = abs(width-size[0]*factor) <= 1 and abs(height-size[1]*factor) <= 1
                        verify(preview.format == "JPEG" and preview.mode == "RGB" and max(width,height) <= 1280 and close, "preview bounds/aspect/no-upsample", id=pid, route=route, actual=[width,height])
                        icc = preview.info.get("icc_profile")
                        is_srgb = bool(icc) and "srgb" in ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).lower()
                        verify(is_srgb, "preview embedded sRGB ICC", id=pid, route=route)
                        preview.load()
                        output_report["preview_size"] = [width,height]
                        preview_checked += 1
                    if old:
                        old_item = next(x for x in old["outputs"] if x["route"] == route)
                        verify(actual_sha == old_item["file_sha256"] == file_sha(contained_path(V1, old_item["native_path"])), "v1 native byte identity", id=pid, route=route)
                        for key in ("preview_path", "crop_path"):
                            verify(file_sha(paths[key]) == file_sha(contained_path(V1,old_item[key])), "v1 ancillary byte identity", id=pid, route=route, key=key)
                        v1_native_checked += 1
                    native_checked += 1
                except Exception:
                    verify(False, "output audit exception", id=pid, route=route, traceback=traceback.format_exc())
            verify(set(record["sheets"]) == {"warm","clean","cinema"}, "three family sheets", id=pid)
            for family, sheet in record["sheets"].items():
                for key, suffix in (("overview","sheet"),("detail","detail")):
                    expected = f"results/{pid}/{family}.{suffix}.jpg"
                    if verify(sheet[key] == expected, "family sheet path", id=pid, family=family, kind=key):
                        with Image.open(contained_path(HERE,sheet[key])) as image:
                            verify(image.format == "JPEG" and image.mode == "RGB" and image.size == (1800,1158), "family sheet dimensions/format", id=pid, family=family, kind=key)
                            image.load()
                        if old:
                            verify(file_sha(HERE/sheet[key]) == file_sha(V1/old["sheets"][family][key]), "v1 family sheet byte identity", id=pid, family=family, kind=key)
            verify(file_sha(source_path) == digest, "source unchanged after audit", id=pid)
            del source
            gc.collect()
            print("AUDITED",pid,len(report["outputs"]),flush=True)
        except Exception:
            verify(False, "photo audit exception", id=pid, traceback=traceback.format_exc())
    verify(native_checked == crop_checked == preview_checked == count*16, "all native/crop/preview outputs audited", native=native_checked,crop=crop_checked,preview=preview_checked)
    verify(reused == len(v1_by_id) == receipt.get("v1_byte_reuse_photo_count"), "all v1 sources reused", actual=reused)
    verify(v1_native_checked == len(v1_by_id)*16, "v1 reused native byte count", actual=v1_native_checked)
    # Recheck every protected entry, not just the manifest files themselves.
    post_runtime = check_manifest(before, "after-audit before source")
    post_preserved = check_manifest(preserved, "after-audit v1 preserved file")
    post_freeze = check_manifest(freeze["files"], "after-audit frozen file")
    for name, path in control_paths.items():
        verify(file_sha(path) == controls[name], "audit control unchanged", control=name)
    for name, digest in evidence_hashes.items():
        verify(file_sha(ROOT/name) == digest, "membership evidence unchanged", path=name)
    return {
        "status":"passed" if not errors else "failed", "auditor":"independent_audit.py",
        "audit_script_sha256":file_sha(Path(__file__)),"created_utc":datetime.now(timezone.utc).isoformat(),
        "scope":"Expanded reused development and historical-development sources only; no heldout photo bytes accessed; not a quality/preference acceptance",
        "independence":"No renderer/LUT/production helper imports; source decoded independently with Pillow orientation+ICC; endpoints independently counted; native/crop/preview integrity checked",
        "runtime":{"python":platform.python_version(),"numpy":np.__version__,"pillow":pillow_version},
        "control_sha256":controls,"source_membership_evidence_sha256":evidence_hashes,
        "checks":checks,"photo_count":len(photos_report),"native_outputs_checked":native_checked,
        "crop_outputs_checked":crop_checked,"preview_outputs_checked":preview_checked,
        "v1_reused_photos":reused,"v1_reused_native_outputs":v1_native_checked,
        "runtime_source_checks":runtime_checks,"v1_preserved_checks":preserved_checks,"freeze_checks":freeze_checks,
        "post_runtime_source_checks":post_runtime,"post_v1_preserved_checks":post_preserved,"post_freeze_checks":post_freeze,
        "source_membership":membership_reports,"failures":errors,"photos":photos_report,
        "elapsed_seconds":time.perf_counter()-began,
    }


if __name__ == "__main__":
    try:
        result = run()
    except Exception:
        result = {"status":"failed","created_utc":datetime.now(timezone.utc).isoformat(),
                  "failures":[{"traceback":traceback.format_exc()}]}
    attempts = HERE / "independent_audit_attempts"
    attempts.mkdir(exist_ok=True)
    attempt = attempts / f"audit-{time.time_ns()}.json"
    encoded = json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    attempt.write_text(encoded,encoding="utf-8")
    (HERE/"independent_native_audit.json").write_text(encoded,encoding="utf-8")
    print(json.dumps({"status":result["status"],"photos":result.get("photo_count",0),
                      "native_outputs":result.get("native_outputs_checked",0),
                      "checks":result.get("checks",0),"failures":len(result["failures"]),
                      "attempt":str(attempt.relative_to(HERE))}))
    sys.exit(0 if result["status"] == "passed" else 1)
