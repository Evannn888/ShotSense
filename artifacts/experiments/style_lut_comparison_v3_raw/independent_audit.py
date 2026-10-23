"""Independent audit of fixed RAW development and native LUT/style outputs.

Reads only selected RAWs that belong to every frozen training split; never
opens expert images or heldout/test RAWs. No renderer, production processing,
LUT helper or model imports. All writes are audit JSON receipts.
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
import rawpy
from PIL import Image, ImageCms, __version__ as pillow_version


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V1 = HERE.with_name("style_lut_comparison_v1")
EXPECTED_PHOTOS = 24
RAW_REDEVELOP_COUNT = 4
LUT_IDS = ("kodak_portra_160", "kodak_portra_400", "fuji_400h",
           "fuji_superia_reala_100", "kodak_kodachrome_64", "fuji_provia_100f")
EXPECTED_ROUTES = {"original", "old_warm_film_70", "old_clean_film_70", "old_teal_orange_70",
                   *{f"{aid}_{dose}" for aid in LUT_IDS for dose in (70,100)}}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024*1024):
            result.update(block)
    return result.hexdigest()


def pixel_sha(array):
    result = hashlib.sha256()
    for top in range(0,len(array),128):
        result.update(np.ascontiguousarray(array[top:top+128]).tobytes())
    return result.hexdigest()


def contained_path(base, relative):
    candidate = Path(relative)
    target = (base/candidate).resolve()
    if candidate.is_absolute() or not target.is_relative_to(base.resolve()):
        raise ValueError("Path escapes audit scope: "+str(relative))
    return target


def relative_root(value):
    value = Path(value)
    if value.is_absolute():
        return value.resolve().relative_to(ROOT).as_posix()
    return contained_path(ROOT,value).relative_to(ROOT).as_posix()


def independent_raw_outputs(path):
    """Literal fixed parameters, deliberately independent of production helpers.

    These enable necessary sensor black/white scaling plus recorded camera WB;
    that normal development step is not histogram automatic exposure. No expert
    WB, photo-dependent exposure, style, sharpening or noise reduction is used.
    """
    common = dict(
        demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,half_size=False,
        four_color_rgb=False,dcb_iterations=0,dcb_enhance=False,
        fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Off,
        noise_thr=None,median_filter_passes=0,use_camera_wb=True,
        use_auto_wb=False,user_wb=None,user_flip=None,user_black=None,
        user_cblack=None,user_sat=None,no_auto_bright=True,auto_bright_thr=.01,
        adjust_maximum_thr=0.,bright=1.,highlight_mode=rawpy.HighlightMode.Clip,
        exp_shift=None,exp_preserve_highlights=0.,no_auto_scale=False,
        chromatic_aberration=(1.,1.),bad_pixels_path=None,
    )
    with rawpy.imread(str(path)) as raw:
        wb = np.asarray(raw.camera_whitebalance[:3],dtype=np.float64)
        if wb.shape != (3,) or not np.isfinite(wb).all() or np.any(wb <= 1e-5):
            raise ValueError("Invalid camera WB; independent audit refuses AWB fallback")
        recorded_wb = list(raw.camera_whitebalance)
        linear = raw.postprocess(**common,output_color=rawpy.ColorSpace.ProPhoto,
                                 output_bps=16,gamma=(1.,1.))
        srgb = raw.postprocess(**common,output_color=rawpy.ColorSpace.sRGB,
                               output_bps=8,gamma=(2.4,12.92))
    return linear,srgb,recorded_wb


def independent_counts(source,target):
    result = dict.fromkeys(("new_black_pixels","new_full_pixels","new_zero_channels",
                            "new_full_channels","changed_pixels"),0)
    for y in range(0,len(source),96):
        before,after = source[y:y+96],target[y:y+96]
        black_before = np.count_nonzero(before,axis=2)==0
        black_after = np.count_nonzero(after,axis=2)==0
        full_before = np.max(before,axis=2)==255
        full_after = np.max(after,axis=2)==255
        result["new_black_pixels"] += int(np.count_nonzero(black_after&~black_before))
        result["new_full_pixels"] += int(np.count_nonzero(full_after&~full_before))
        result["new_zero_channels"] += int(np.count_nonzero((after==0)&(before>0)))
        result["new_full_channels"] += int(np.count_nonzero((after==255)&(before<255)))
        result["changed_pixels"] += int(np.count_nonzero(np.max(after!=before,axis=2)))
    result["pixel_count"] = int(source.shape[0]*source.shape[1])
    return result


def split_references(candidates):
    """Normalize frozen source-selector evidence; supports rows or path→hash."""
    rows = candidates.get("split_manifests",candidates.get("split_files",[]))
    if isinstance(rows,dict):
        return [{"path":key,"sha256":value} for key,value in rows.items()]
    return rows


def baseline_rows(receipt):
    return receipt.get("photos",receipt.get("records",[]))


def baseline_value(row,*names):
    for name in names:
        if name in row:
            return row[name]
    raise KeyError("Baseline receipt lacks "+" / ".join(names))


def json_sha(value):
    encoded = json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def expected_pipeline_values():
    common = {
        "demosaic_algorithm":"AHD","half_size":False,"four_color_rgb":False,
        "dcb_iterations":0,"dcb_enhance":False,"fbdd_noise_reduction":"Off",
        "noise_thr":None,"median_filter_passes":0,"use_camera_wb":True,
        "use_auto_wb":False,"user_wb":None,"user_flip":None,"user_black":None,
        "user_cblack":None,"user_sat":None,"no_auto_bright":True,
        "auto_bright_thr":.01,"adjust_maximum_thr":0.,"bright":1.,
        "highlight_mode":"Clip","exp_shift":None,"exp_preserve_highlights":0.,
        "no_auto_scale":False,"chromatic_aberration":[1.,1.],"bad_pixels_path":None,
    }
    outputs = {
        "prophoto16":{"output_color":"ProPhoto","output_bps":16,"gamma":[1.,1.]},
        "srgb8":{"output_color":"sRGB","output_bps":8,"gamma":[2.4,12.92]},
    }
    return common,outputs


def without_roi_review_annotations(manifest):
    """Ignore only explicitly authorized, source-only ROI annotation fields."""
    result = {key:value for key,value in manifest.items() if key not in ("photos","source_only_root_review")}
    allowed = {"roi_center","roi_status","roi_source_review_note"}
    result["photos"] = [
        {key:value for key,value in row.items() if key not in allowed}
        for row in manifest["photos"]
    ]
    return result


def run():
    began = time.perf_counter()
    paths = {
        "run_receipt":HERE/"run_receipt.json",
        "source_candidates":HERE/"source_candidates.json",
        "source_candidates_pre_roi":HERE/"source_candidates_pre_roi.json",
        "source_only_review":HERE/"source_review/source_only_review.json",
        "baseline_receipt":HERE/"baseline_receipt.json",
        "raw_source_candidates":HERE/"source_candidates_raw.json",
        "preparation_freeze":HERE/"preparation_freeze.json",
        "freeze":HERE/"freeze.json",
        "before_source_manifest":HERE/"before_source_manifest.json",
    }
    if not paths["run_receipt"].is_file():
        raise RuntimeError("Full RAW style render is incomplete; run_receipt.json is missing")
    # Additional preservation manifests are data, not executable helpers.
    for name in ("v1_preserved_files.json","v2_preserved_files.json","preserved_files.json"):
        if (HERE/name).is_file():
            paths[name.removesuffix(".json")] = HERE/name
    control_sha = {key:file_sha(path) for key,path in paths.items()}
    receipt = read_json(paths["run_receipt"])
    candidates = read_json(paths["source_candidates"])
    pre_roi_candidates = read_json(paths["source_candidates_pre_roi"])
    source_only_review = read_json(paths["source_only_review"])
    baselines = read_json(paths["baseline_receipt"])
    raw_candidates = read_json(paths["raw_source_candidates"])
    preparation_freeze = read_json(paths["preparation_freeze"])
    freeze = read_json(paths["freeze"])
    before = read_json(paths["before_source_manifest"])
    errors = []
    checks = 0

    def verify(condition,label,**details):
        nonlocal checks
        checks += 1
        if not condition:
            errors.append({"check":label,**details})
        return bool(condition)

    photos = candidates["photos"]
    records = receipt["photos"]
    baseline_records = baseline_rows(baselines)
    selected_by_id = {row["id"]:row for row in photos}
    original_by_id = {row["id"]:row for row in raw_candidates["photos"]}
    baseline_by_id = {row["id"]:row for row in baseline_records}
    verify(len(photos)==len(selected_by_id)==EXPECTED_PHOTOS,"24 unique source IDs")
    verify(len({row["raw_sha256"] for row in photos})==EXPECTED_PHOTOS,"24 distinct RAW SHA256")
    verify(len(baseline_records)==len(baseline_by_id)==EXPECTED_PHOTOS,"24 unique baseline records")
    verify(set(baseline_by_id)==set(selected_by_id),"source/baseline ID mapping")
    verify(set(original_by_id)==set(selected_by_id) and len(original_by_id)==EXPECTED_PHOTOS,"original RAW/final source ID mapping")
    verify(len(records)==len({row["id"] for row in records})==EXPECTED_PHOTOS,"24 unique rendered source IDs")
    verify({row["id"] for row in records}==set(selected_by_id),"source/render ID mapping")
    verify(receipt["photo_count"]==EXPECTED_PHOTOS and receipt["native_output_count"]==EXPECTED_PHOTOS*16,"receipt expected counts")
    verify(receipt.get("all_frozen_files_unchanged") is True,"render frozen-file status")
    verify(receipt["freeze_sha256"]==control_sha["freeze"],"render freeze binding")
    verify(baselines.get("status")=="complete" and baselines.get("photo_count")==EXPECTED_PHOTOS and baselines.get("errors")==[] and baselines.get("all_frozen_files_unchanged") is True,"baseline aggregate completion")
    verify(baselines["source_manifest_sha256"]==control_sha["raw_source_candidates"]==candidates["source_manifest_sha256"],"original RAW selection receipt binding")
    verify(baselines["preparation_freeze_sha256"]==control_sha["preparation_freeze"]==candidates["preparation_freeze_sha256"],"preparation freeze receipt binding")
    verify(relative_root(candidates["source_manifest"])==paths["raw_source_candidates"].relative_to(ROOT).as_posix(),"derived manifest original RAW source path")
    verify(baselines["derived_source_manifest_sha256"]==control_sha["source_candidates_pre_roi"],"baseline original derived manifest archive SHA256")
    verify(without_roi_review_annotations(candidates)==without_roi_review_annotations(pre_roi_candidates),"final source changes restricted to allowed ROI annotations")
    pre_roi_by_id = {row["id"]:row for row in pre_roi_candidates["photos"]}
    review_rows = source_only_review["records"]
    review_by_id = {row["id"]:row for row in review_rows}
    verify(source_only_review.get("status")=="complete_before_style_render" and source_only_review.get("photo_count")==EXPECTED_PHOTOS and len(review_rows)==len(review_by_id)==EXPECTED_PHOTOS and set(review_by_id)==set(selected_by_id),"complete source-only ROI review coverage")
    root_review = candidates.get("source_only_root_review",{})
    verify(root_review.get("pre_roi_source_manifest")==paths["source_candidates_pre_roi"].relative_to(ROOT).as_posix() and root_review.get("pre_roi_source_manifest_sha256")==control_sha["source_candidates_pre_roi"],"final source-only review archive reference")
    for pid,row in selected_by_id.items():
        review = review_by_id.get(pid,{})
        before_row = pre_roi_by_id.get(pid,{})
        verify(review.get("roi_before")==before_row.get("roi_center") and review.get("roi_center")==row.get("roi_center") and review.get("notes")==row.get("roi_source_review_note") and review.get("base_preview")==baseline_by_id[pid]["preview_path"],"source-only reviewed ROI/notes/base mapping",id=pid)

    # Verify every expected split independently; no photo data is read here.
    expected_split_names = {
        "data/processed/splits.json","data/processed/model_vnext/splits.json",
        *{path.relative_to(ROOT).as_posix() for path in (ROOT/"artifacts/experiments/model_vnext").glob("*/split_manifest.json")},
    }
    split_rows = split_references(candidates)
    verify(len(split_rows)==13 and len({row["path"] for row in split_rows})==13,"13 unique split references")
    verify({row["path"] for row in split_rows}==expected_split_names,"complete independently discovered split coverage")
    train_intersection = None
    split_checks = []
    all_splits_valid = True
    for row in split_rows:
        path = contained_path(ROOT,row["path"])
        digest = file_sha(path)
        matched = verify(digest==row["sha256"]==freeze["files"].get(row["path"]),"split reference/freeze SHA256",path=row["path"])
        all_splits_valid = all_splits_valid and matched
        split = read_json(path)["splits"]
        train = {value.lower() for value in split["train"]}
        nontrain = {value.lower() for key,values in split.items() if key!="train" for value in values}
        disjoint = verify(not train.intersection(nontrain),"train/nontrain disjoint",path=row["path"])
        all_splits_valid = all_splits_valid and disjoint
        train_intersection = train if train_intersection is None else train_intersection.intersection(train)
        split_checks.append({"path":row["path"],"sha256":digest,"train_count":len(train),"nontrain_count":len(nontrain)})
    train_intersection = train_intersection or set()
    verify(len(train_intersection)==candidates["strict_train_intersection_count"],"strict training intersection count",actual=len(train_intersection))
    authorized = {}
    raw_root = (ROOT/"data/raw/dngs").resolve()
    for row in photos:
        pid = row["id"]
        raw_path = contained_path(ROOT,row["raw_path"])
        raw_id = row["raw_id"].lower()
        original_row = original_by_id.get(pid,{})
        # Metadata membership/root/identity must pass BEFORE hashing RAW bytes.
        member = (
            all_splits_valid and row.get("split")=="train"
            and raw_id in train_intersection
            and raw_path.name.lower()==raw_id and raw_path.suffix.lower()==".dng"
            and raw_path.parent==raw_root
            and original_row.get("raw_id")==row["raw_id"]
            and original_row.get("raw_path")==row["raw_path"]
            and original_row.get("raw_sha256")==row["raw_sha256"]
            and original_row.get("split")=="train"
        )
        if not verify(member,"authorized RAW training intersection/root mapping",id=pid,raw_id=raw_id):
            continue
        claimed_membership = original_row.get("strict_split_membership",[])
        verify(len(claimed_membership)==13 and {item["path"] for item in claimed_membership}==expected_split_names and all(item.get("split")=="train" for item in claimed_membership),"RAW per-photo 13-split membership evidence",id=pid)
        base = baseline_by_id.get(pid)
        if not verify(base is not None,"baseline exists for RAW",id=pid):
            continue
        baseline_path = contained_path(HERE,base["base_path"])
        expected_base = f"baselines/{pid}/base.png"
        identity = (
            base["raw_path"]==row["raw_path"] and base["raw_sha256"]==row["raw_sha256"]
            and base["base_path"]==expected_base
            and relative_root(row["path"])==baseline_path.relative_to(ROOT).as_posix()
            and row["sha256"]==base["base_sha256"]
            and row.get("source_kind")==base.get("source_kind")=="raw_baseline"
            and row.get("base_label")==base.get("base_label")=="未修 RAW 的固定基础显影"
        )
        if verify(identity,"RAW to baseline PNG source mapping",id=pid):
            authorized[pid] = (raw_path,baseline_path)
    verify(len(authorized)==EXPECTED_PHOTOS,"all 24 RAW sources authorized before data read")
    approved_photo_paths = {path for pair in authorized.values() for path in pair}
    for pid in authorized:
        row = selected_by_id[pid]
        if row.get("cache_path"):
            cache = contained_path(ROOT,row["cache_path"])
            cache_name = Path(row["raw_id"]).with_suffix(".jpg").name
            cache_ok = cache.parent==(ROOT/"data/processed/images").resolve() and cache.name==cache_name
            if verify(cache_ok,"selected RAW semantic-cache source mapping",id=pid):
                approved_photo_paths.add(cache)

    def audit_hash_manifest(manifest,label):
        results = []
        for name,expected in manifest.items():
            try:
                path = contained_path(ROOT,name)
                if name.startswith("data/") and path not in approved_photo_paths:
                    # Metadata/split/config files can be frozen, unselected image
                    # bytes cannot. No expert or heldout image is opened.
                    if path.suffix.lower() not in (".json",".txt",".md",".npz"):
                        verify(False,label+" refuses unselected photo",path=name)
                        continue
                actual = file_sha(path)
                matched = verify(actual==expected,label+" SHA256",path=name,actual=actual,expected=expected)
                results.append({"path":name,"sha256":actual,"matches":matched})
            except Exception:
                verify(False,label+" hash exception",path=name,traceback=traceback.format_exc())
        return results

    protected_manifests = {"before_source_manifest":before}
    for name,path in paths.items():
        if "preserved_files" in name:
            protected_manifests[name] = read_json(path)
    protected_start = {name:audit_hash_manifest(value,name) for name,value in protected_manifests.items()}
    freeze_start = audit_hash_manifest(freeze["files"],"freeze start")
    preparation_start = audit_hash_manifest(preparation_freeze["files"],"preparation freeze start")
    for name,path in paths.items():
        if name in ("run_receipt","freeze"):
            continue
        relative = path.relative_to(ROOT).as_posix()
        verify(freeze["files"].get(relative)==control_sha[name],"audit control is frozen",control=name,path=relative)

    # Compare the serialized RAW pipeline to literal audit parameters/versions.
    def check_pipeline(config,pid):
        expected_common,expected_outputs = expected_pipeline_values()
        verify(config.get("version")=="linear-libraw-d50-v1" and config.get("missing_camera_wb")=="reject","RAW fixed pipeline version/WB rejection",id=pid)
        verify(config.get("common_raw_params")==expected_common and config.get("outputs")==expected_outputs,"RAW literal no-extra-adjustment parameters",id=pid)
        dependencies = config["dependencies"]
        verify(dependencies.get("rawpy")==rawpy.__version__ and dependencies.get("libraw")==list(rawpy.libraw_version) and dependencies.get("numpy")==np.__version__,"RAW runtime version binding",id=pid)

    # Frozen table identity remains the same as v1; no new film tuning.
    assets = read_json(HERE/"assets/manifest.json")
    old_assets = read_json(V1/"assets/manifest.json")
    old_by_id = {row["id"]:row for row in old_assets["assets"]}
    verify({row["id"] for row in assets["assets"]}==set(LUT_IDS),"six original LUT identities")
    verify(assets["pinned_commit"]==old_assets["pinned_commit"],"same LUT upstream commit")
    for row in assets["assets"]:
        actual = file_sha(contained_path(HERE/"assets",row["local_path"]))
        verify(actual==row["sha256"]==old_by_id[row["id"]]["sha256"],"unchanged LUT bytes",asset=row["id"])

    sorted_ids = sorted(selected_by_id)
    redevelop_indexes = (0,len(sorted_ids)//3,2*len(sorted_ids)//3,len(sorted_ids)-1)
    redevelop_ids = {sorted_ids[index] for index in redevelop_indexes}
    verify(len(redevelop_ids)==RAW_REDEVELOP_COUNT,"four predeclared RAW redevelop IDs")
    raw_redevelop_report = []
    photos_report = []
    native_checked = crop_checked = preview_checked = 0
    for record in records:
        pid = record["id"]
        report = {"id":pid,"outputs":[]}
        photos_report.append(report)
        if pid not in authorized:
            continue
        raw_path,base_path = authorized[pid]
        row = selected_by_id[pid]
        base = baseline_by_id[pid]
        try:
            raw_sha = file_sha(raw_path)
            source_file_sha = file_sha(base_path)
            if not verify(raw_sha==row["raw_sha256"]==base["raw_sha256"] and source_file_sha==base["base_sha256"]==row["sha256"],"RAW and fixed baseline file SHA256",id=pid):
                continue
            # Header-only identification for all 24, no embedded thumbnail use.
            with rawpy.RawPy() as header:
                header.open_file(str(raw_path))
                wb = np.asarray(header.camera_whitebalance[:3],np.float64)
                verify(wb.shape==(3,) and np.isfinite(wb).all() and np.all(wb>1e-5),"all RAW camera WB valid",id=pid)
                report["camera_wb_header"] = list(header.camera_whitebalance)
                report["sensor_size"] = [header.sizes.raw_width,header.sizes.raw_height]
                expected_wb = original_by_id[pid].get("camera",{}).get("camera_whitebalance")
                if expected_wb is not None:
                    verify(list(header.camera_whitebalance)==expected_wb,"RAW header WB matches source-only manifest",id=pid)
            check_pipeline(base["PIPELINE_CONFIG"],pid)
            verify(base.get("pipeline_version")=="linear-libraw-d50-v1","baseline pipeline version",id=pid)
            verify(base["PIPELINE_CONFIG"]==baselines["PIPELINE_CONFIG"] and json_sha(base["PIPELINE_CONFIG"])==base["pipeline_config_sha256"],"baseline complete pipeline/config SHA256",id=pid)
            verify(base["preparation_freeze_sha256"]==control_sha["preparation_freeze"],"baseline per-photo preparation binding",id=pid)
            for name,digest in base["production_code_sha256"].items():
                verify(preparation_freeze["files"].get(name)==digest==freeze["files"].get(name)==file_sha(contained_path(ROOT,name)),"baseline frozen production source identity",id=pid,path=name)
            for flag in ("raw_source_unchanged","png_exact_roundtrip","srgb_marker"):
                verify(base.get(flag) is True,"baseline generation metadata",id=pid,flag=flag)
            individual_record = {key:value for key,value in base.items() if key not in ("record_path","record_sha256","reused_this_run")}
            base_record_path = contained_path(HERE,base["record_path"])
            verify(base["record_path"]==f"baselines/{pid}/record.json" and file_sha(base_record_path)==base["record_sha256"] and read_json(base_record_path)==individual_record,"baseline individual/aggregate receipt identity",id=pid)
            verify(base.get("production_develop_calls")==1 and base.get("source_kind")=="raw_baseline","single production RAW baseline development",id=pid)
            with Image.open(base_path) as image:
                verify(image.format=="PNG" and image.mode=="RGB" and image.info.get("srgb")==0,"RAW baseline PNG RGB sRGB intent0",id=pid)
                source = np.asarray(image).copy()
            size = [int(source.shape[1]),int(source.shape[0])]
            source_pixel_sha = pixel_sha(source)
            verify(source.dtype==np.uint8 and source.ndim==3 and source.shape[2]==3,"RAW baseline uint8 RGB",id=pid)
            verify(size==base["size"]==record["size"]==row["actual_dimensions_px"],"RAW baseline native dimensions",id=pid,actual=size)
            verify(source_pixel_sha==base["srgb8_pixel_sha256"]==record["decoded_pixel_sha256"],"RAW baseline pixel hash binding",id=pid)
            verify(base["srgb8_shape"]==list(source.shape) and base["srgb8_dtype"]==source.dtype.str and base["prophoto16_shape"]==list(source.shape) and base["prophoto16_dtype"]==np.dtype(np.uint16).str,"baseline dual-output declared dtype/geometry",id=pid)
            verify(record["source_path"]==row["path"] and record["source_sha256"]==source_file_sha,"style input is exact RAW baseline PNG",id=pid)
            verify(record.get("source_kind")=="raw_baseline" and record.get("raw_path")==row["raw_path"] and record.get("raw_sha256")==raw_sha,"style receipt carries original RAW identity",id=pid)
            verify(record.get("icc_converted") is False,"baseline source no second ICC conversion",id=pid)
            if pid in redevelop_ids:
                started = time.perf_counter()
                linear,fresh_srgb,wb = independent_raw_outputs(raw_path)
                fresh_linear_sha,fresh_srgb_sha = pixel_sha(linear),pixel_sha(fresh_srgb)
                verify(linear.dtype==np.uint16 and fresh_srgb.dtype==np.uint8 and linear.shape==fresh_srgb.shape==source.shape,"independent RAW dual-output dtype/geometry",id=pid)
                verify(fresh_linear_sha==base["prophoto16_pixel_sha256"],"independent ProPhoto16 RAW pixel reproduction",id=pid,actual=fresh_linear_sha)
                verify(fresh_srgb_sha==base["srgb8_pixel_sha256"] and np.array_equal(fresh_srgb,source),"independent sRGB8 RAW baseline reproduction",id=pid,actual=fresh_srgb_sha)
                raw_redevelop_report.append({"id":pid,"prophoto16_pixel_sha256":fresh_linear_sha,"srgb8_pixel_sha256":fresh_srgb_sha,"camera_whitebalance":wb,"elapsed_seconds":time.perf_counter()-started})
                del linear,fresh_srgb
            preview_base = contained_path(HERE,base["preview_path"])
            verify(file_sha(preview_base)==base["preview_sha256"],"baseline preview SHA256",id=pid)
            with Image.open(preview_base) as baseline_preview:
                width,height = baseline_preview.size
                factor = min(1.,1280/max(size))
                close = abs(width-size[0]*factor)<=1 and abs(height-size[1]*factor)<=1
                profile_bytes = baseline_preview.info.get("icc_profile")
                srgb_profile = bool(profile_bytes) and "srgb" in ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(profile_bytes))).lower()
                verify(baseline_preview.format=="JPEG" and baseline_preview.mode=="RGB" and list(baseline_preview.size)==base["preview_size"] and max(width,height)<=1280 and close,"baseline preview dimensions/no-upsample",id=pid)
                verify(srgb_profile and hashlib.sha256(profile_bytes).hexdigest()==base["preview_icc_sha256"],"baseline preview sRGB ICC identity",id=pid)
                baseline_preview.load()
            outputs = record["outputs"]
            verify(len(outputs)==len({item["route"] for item in outputs})==16 and {item["route"] for item in outputs}==EXPECTED_ROUTES,"16 exact frozen routes",id=pid)
            verify(read_json(HERE/"results"/pid/"record.json")==record,"style per-photo/aggregate receipt identity",id=pid)
            left,top,right,bottom = record["roi_box"]
            roi_valid = all(isinstance(x,int) for x in (left,top,right,bottom)) and 0<=left<right<=size[0] and 0<=top<bottom<=size[1] and right-left==bottom-top==512
            verify(roi_valid,"valid native 512 ROI",id=pid)
            cx,cy = row["roi_center"]
            x = max(0,min(size[0]-512,round(size[0]*cx)-256))
            y = max(0,min(size[1]-512,round(size[1]*cy)-256))
            verify([left,top,right,bottom]==[x,y,x+512,y+512],"source-predeclared ROI mapping",id=pid)
            report.update({"raw_path":row["raw_path"],"raw_sha256":raw_sha,"base_path":base["base_path"],"base_sha256":source_file_sha,"baseline_pixel_sha256":source_pixel_sha,"size":size})
            for item in outputs:
                route = item["route"]
                output_report = {"route":route}
                report["outputs"].append(output_report)
                try:
                    output_paths = {}
                    for key,suffix in (("native_path",".png"),("crop_path",".crop.png"),("preview_path",".preview.jpg")):
                        if not verify(item[key]==f"results/{pid}/{route}{suffix}","output path scope",id=pid,route=route,key=key):
                            raise ValueError("Unexpected output path")
                        output_paths[key] = contained_path(HERE,item[key])
                    native = output_paths["native_path"]
                    actual_sha = file_sha(native)
                    verify(actual_sha==item["file_sha256"],"native file SHA256",id=pid,route=route)
                    with native.open("rb") as stream:
                        header = stream.read(29)
                    verify(header[:8]==b"\x89PNG\r\n\x1a\n" and header[12:16]==b"IHDR" and header[24:26]==bytes((8,2)),"native truecolor8 PNG header",id=pid,route=route)
                    with Image.open(native) as image:
                        verify(image.format=="PNG" and image.mode=="RGB" and list(image.size)==size and image.info.get("srgb")==0,"native PNG mode/dimensions/sRGB",id=pid,route=route)
                        pixels = np.asarray(image)
                        compatible = verify(pixels.dtype==np.uint8 and pixels.shape==source.shape,"native uint8 shape",id=pid,route=route)
                        actual_pixel_sha = pixel_sha(pixels)
                        verify(actual_pixel_sha==item["pixel_sha256"],"native decoded pixel SHA256",id=pid,route=route)
                        endpoint = independent_counts(source,pixels) if compatible else None
                        verify(endpoint==item["endpoint_counts"],"independent source-relative endpoint counts",id=pid,route=route,actual=endpoint,expected=item["endpoint_counts"])
                        for flag in ("native_dimensions_verified","png_exact_roundtrip","srgb_marker"):
                            verify(item.get(flag) is True,"native renderer metadata flag",id=pid,route=route,flag=flag)
                        meta = item["metadata"]
                        if route=="original":
                            verify(actual_pixel_sha==source_pixel_sha and meta.get("type")=="source","baseline route exact pixel identity",id=pid)
                        elif route.startswith("old_"):
                            verify(meta.get("preset")==route[4:-3] and meta.get("style_strength")==.7 and meta.get("technical_strength")==0.,"current fixed preset/dose",id=pid,route=route)
                            verify(meta.get("source_sha256")==source_pixel_sha and meta.get("base_sha256")==source_pixel_sha and meta.get("output_sha256")==actual_pixel_sha and meta.get("source_size")==size,"current style pixel provenance",id=pid,route=route)
                        else:
                            aid,dose = route.rsplit("_",1)
                            verify(meta.get("asset")==aid and meta.get("strength")==int(dose)/100 and meta.get("technical_strength")==0. and meta.get("interpolation")=="trilinear","LUT fixed asset/dose",id=pid,route=route)
                        if roi_valid:
                            with Image.open(output_paths["crop_path"]) as crop:
                                verify(crop.format=="PNG" and crop.mode=="RGB" and crop.size==(512,512) and crop.info.get("srgb")==0,"native crop PNG/size/sRGB",id=pid,route=route)
                                crop_pixels = np.asarray(crop)
                                verify(np.array_equal(crop_pixels,pixels[top:bottom,left:right]),"crop exact native ROI pixels",id=pid,route=route)
                                output_report["crop_pixel_sha256"] = pixel_sha(crop_pixels)
                                crop_checked += 1
                        output_report.update({"file_sha256":actual_sha,"pixel_sha256":actual_pixel_sha,"endpoint_counts":endpoint})
                        del pixels
                    with Image.open(output_paths["preview_path"]) as preview:
                        width,height = preview.size
                        scale = min(1.,1280/max(size))
                        close = abs(width-size[0]*scale)<=1 and abs(height-size[1]*scale)<=1
                        verify(preview.format=="JPEG" and preview.mode=="RGB" and max(width,height)<=1280 and close,"preview bounds/aspect/no-upsample",id=pid,route=route,actual=[width,height])
                        icc = preview.info.get("icc_profile")
                        is_srgb = bool(icc) and "srgb" in ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).lower()
                        verify(is_srgb,"preview explicit sRGB ICC",id=pid,route=route)
                        preview.load()
                        output_report["preview_size"] = [width,height]
                        preview_checked += 1
                    native_checked += 1
                except Exception:
                    verify(False,"output audit exception",id=pid,route=route,traceback=traceback.format_exc())
            verify(set(record["sheets"])=={"warm","clean","cinema"},"three family comparison sheets",id=pid)
            for family,table in record["sheets"].items():
                for key,suffix in (("overview","sheet"),("detail","detail")):
                    expected = f"results/{pid}/{family}.{suffix}.jpg"
                    if verify(table[key]==expected,"comparison sheet path",id=pid,family=family,kind=key):
                        with Image.open(contained_path(HERE,table[key])) as sheet:
                            verify(sheet.format=="JPEG" and sheet.mode=="RGB" and sheet.size==(1800,1158),"comparison sheet format/dimensions",id=pid,family=family,kind=key)
                            sheet.load()
            verify(file_sha(raw_path)==raw_sha==row["raw_sha256"] and file_sha(base_path)==source_file_sha==base["base_sha256"],"RAW and baseline unchanged after photo audit",id=pid)
            del source
            gc.collect()
            print("AUDITED",pid,len(report["outputs"]),flush=True)
        except Exception:
            verify(False,"photo audit exception",id=pid,traceback=traceback.format_exc())
    verify(native_checked==crop_checked==preview_checked==EXPECTED_PHOTOS*16,"all 384 native/crop/preview outputs audited",native=native_checked,crop=crop_checked,preview=preview_checked)
    verify(len(raw_redevelop_report)==RAW_REDEVELOP_COUNT,"four independent RAW dual-output reproductions",actual=len(raw_redevelop_report))
    protected_end = {name:audit_hash_manifest(value,"after "+name) for name,value in protected_manifests.items()}
    freeze_end = audit_hash_manifest(freeze["files"],"freeze end")
    preparation_end = audit_hash_manifest(preparation_freeze["files"],"preparation freeze end")
    for name,path in paths.items():
        verify(file_sha(path)==control_sha[name],"audit control unchanged",control=name)
    for row in split_rows:
        verify(file_sha(ROOT/row["path"])==row["sha256"],"split unchanged after audit",path=row["path"])
    return {
        "status":"passed" if not errors else "failed","auditor":"independent_audit.py",
        "audit_script_sha256":file_sha(Path(__file__)),"created_utc":datetime.now(timezone.utc).isoformat(),
        "scope":"24 original RAW sources within all 13 training splits; fixed camera-WB base development; no expert image or heldout/test RAW bytes accessed; not user preference acceptance",
        "independence":"No renderer/production/LUT imports. Four sorted-position-selected RAWs independently redeveloped from literal parameters in one context/two postprocess calls; all source/base/native/crop/preview hashes and metadata inspected; endpoints independently recounted",
        "baseline_semantics":"Necessary sensor black/white scaling, recorded camera WB, demosaic and explicit sRGB encoding are fixed development; no histogram auto-brightening or extra exposure/style adjustment; not a camera JPEG or unprocessed displayable pixel image",
        "runtime":{"python":platform.python_version(),"numpy":np.__version__,"pillow":pillow_version,"rawpy":rawpy.__version__,"libraw":list(rawpy.libraw_version)},
        "checks":checks,"photo_count":len(photos_report),"native_outputs_checked":native_checked,
        "crop_outputs_checked":crop_checked,"preview_outputs_checked":preview_checked,
        "control_sha256":control_sha,"split_checks":split_checks,
        "strict_train_intersection_count":len(train_intersection),"raw_redevelop_ids":sorted(redevelop_ids),
        "raw_redevelopment":raw_redevelop_report,"protected_start":protected_start,"protected_end":protected_end,
        "freeze_start":freeze_start,"freeze_end":freeze_end,"photos":photos_report,"failures":errors,
        "preparation_freeze_start":preparation_start,"preparation_freeze_end":preparation_end,
        "elapsed_seconds":time.perf_counter()-began,
    }


if __name__ == "__main__":
    try:
        result = run()
    except Exception:
        result = {"status":"failed","created_utc":datetime.now(timezone.utc).isoformat(),
                  "failures":[{"traceback":traceback.format_exc()}]}
    attempts = HERE/"independent_audit_attempts"
    attempts.mkdir(exist_ok=True)
    attempt = attempts/f"audit-{time.time_ns()}.json"
    encoded = json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    attempt.write_text(encoded,encoding="utf-8")
    (HERE/"independent_native_audit.json").write_text(encoded,encoding="utf-8")
    print(json.dumps({"status":result["status"],"photos":result.get("photo_count",0),
                      "native_outputs":result.get("native_outputs_checked",0),
                      "checks":result.get("checks",0),"failures":len(result["failures"]),
                      "attempt":str(attempt.relative_to(HERE))}))
    sys.exit(0 if result["status"]=="passed" else 1)
