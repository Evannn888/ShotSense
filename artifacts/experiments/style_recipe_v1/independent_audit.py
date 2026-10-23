"""Read-only native trial audit; no renderer, technical/style or LUT helper imports.

Fixed source rules and technical crops are recomputed independently. Combined
LUT routes are bound to the verified full technical endpoint and also checked
against a float64 eight-corner reference on the native crop. One-code rounding
differences from the production float32 sampler are reported explicitly.
"""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import traceback

import cv2
import numpy as np
from PIL import Image, ImageCms

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CORE=HERE.with_name("style_lut_comparison_v3_raw")
REUSED=("original","old_warm_film_70","old_clean_film_70","old_teal_orange_70","kodak_portra_400_70","fuji_400h_70")
NEW=("technical_auto","technical_balanced","technical_mood","balanced_portra400_70","balanced_fuji400h_70","balanced_teal_70","auto_portra400_70")
ROUTES=set(REUSED+NEW)
X=np.asarray([0.,.02,.08,.20,.38,.58,.78,.92,1.],np.float64)
Y=np.asarray([0.,.026,.112,.260,.445,.620,.790,.920,1.],np.float64)
LUMA=np.asarray([.2126,.7152,.0722],np.float32)


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def pixel_sha(a):
    h=hashlib.sha256()
    for y in range(0,len(a),128):h.update(np.ascontiguousarray(a[y:y+128]).tobytes())
    return h.hexdigest()
def plan_sha(a):return hashlib.sha256(json.dumps(a,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def local(base,value):
    p=(base/value).resolve()
    if Path(value).is_absolute() or not p.is_relative_to(base.resolve()):raise ValueError("Non-local path: "+str(value))
    return p
def counts(a,b):
    r=dict.fromkeys(("new_black_pixels","new_full_pixels","new_zero_channels","new_full_channels","changed_pixels"),0)
    for y in range(0,len(a),96):
        s,t=a[y:y+96],b[y:y+96]
        r["new_black_pixels"]+=int(np.count_nonzero((np.count_nonzero(t,axis=2)==0)&(np.count_nonzero(s,axis=2)>0)))
        r["new_full_pixels"]+=int(np.count_nonzero((np.max(t,axis=2)==255)&(np.max(s,axis=2)<255)))
        r["new_zero_channels"]+=int(np.count_nonzero((t==0)&(s>0)))
        r["new_full_channels"]+=int(np.count_nonzero((t==255)&(s<255)))
        r["changed_pixels"]+=int(np.count_nonzero(np.max(t!=s,axis=2)))
    r["pixel_count"]=int(a.shape[0]*a.shape[1]);return r


def literal_policy(source):
    h,w=source.shape[:2]
    sample=source[::max(1,(h+255)//256),::max(1,(w+255)//256)]
    luma=(sample.astype(np.float32)/255.)@LUMA
    effective=luma[(luma>=.035)&(luma<=.85)]
    stats={"sample_size":[int(sample.shape[1]),int(sample.shape[0])],
        "encoded_luma_q10_q50_q90":[float(x) for x in np.percentile(luma,[10,50,90])],
        "channel_range_p95_codes":float(np.percentile(np.ptp(sample.astype(np.int16),axis=-1),95)),
        "dark_fraction":float((luma<.035).mean()),
        "midtone_fraction":float(((luma>=.04)&(luma<=.55)).mean()),
        "highlight_fraction":float((luma>.85).mean()),
        "effective_fraction":float(len(effective)/luma.size),
        "effective_median":float(np.median(effective)) if len(effective) else None}
    if stats["channel_range_p95_codes"]<=2 or stats["dark_fraction"]>.40 or stats["midtone_fraction"]<.45 or stats["effective_median"] is None or stats["effective_median"]>=.30:
        requested=0.
    else:requested=min(1.,max(0.,(.30-stats["effective_median"])/.18))
    dose=min(requested,.70)
    if stats["highlight_fraction"]>.08:dose=min(dose,.65)
    return stats,requested,dose


def literal_technical(source,dose):
    if dose==0:return source.copy()
    # Deliberately use literal knots, never a curve imported from implementation.
    yy=X+float(dose)*(Y-X)
    pix=source.astype(np.float32)/np.float32(255.)
    lum=pix@LUMA
    mapped=np.interp(lum,X,yy).astype(np.float32)
    target=lum+(mapped-lum)
    gain=target/np.maximum(lum,np.float32(1e-8))
    ceiling=np.where(np.any(source==255,axis=-1),1.,254./255.)
    gain=np.minimum(gain,ceiling/np.maximum(np.max(pix,axis=-1),np.float32(1e-8)))
    result=(np.clip(pix*gain[...,None],0.,1.)*255.+.5).astype(np.uint8)
    bad=((np.count_nonzero(result,axis=2)==0)&(np.count_nonzero(source,axis=2)>0))|((np.max(result,axis=2)==255)&(np.max(source,axis=2)<255))
    result[bad]=source[bad]
    return result


def load_table(path):
    with Path(path).open("rb") as f:header=f.read(29)
    if header[:8]!=b"\x89PNG\r\n\x1a\n" or header[24:26]!=bytes((16,2)):raise ValueError("Expected frozen 16-bit truecolor Hald")
    bgr=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if bgr.dtype!=np.uint16 or bgr.shape!=(512,512,3):raise ValueError("Unexpected Hald shape/dtype")
    return (bgr[...,::-1].reshape(64,64,64,3).astype(np.float32)/np.float32(65535.)).astype(np.float64)


def independent_lut_reference(rgb,table):
    """Float64 eight-corner sum, separate from float32 staged interpolation."""
    p=rgb.astype(np.float64)/255.*63.
    low=np.floor(p).astype(np.intp);fraction=p-low
    result=np.zeros(rgb.shape,np.float64)
    for rb in (0,1):
        for gb in (0,1):
            for bb in (0,1):
                r=np.minimum(low[...,0]+rb,63);g=np.minimum(low[...,1]+gb,63);b=np.minimum(low[...,2]+bb,63)
                weight=(fraction[...,0] if rb else 1-fraction[...,0])*(fraction[...,1] if gb else 1-fraction[...,1])*(fraction[...,2] if bb else 1-fraction[...,2])
                result+=table[b,g,r]*weight[...,None]
    return np.floor(rgb.astype(np.float64)*.3+result*255.*.7+.5).clip(0,255).astype(np.uint8)


def bounded_gain(source,target):
    for y in range(0,len(source),128):
        original=source[y:y+128];result=target[y:y+128]
        if np.any(result<original) or np.any(result.astype(np.float64)>original.astype(np.float64)*1.4+.501):return False
    return True


def run():
    started=time.perf_counter();receipt_path=HERE/"run_receipt.json"
    if not receipt_path.is_file():raise RuntimeError("Trial render receipt is not complete")
    frozen=read(HERE/"freeze.json");receipt=read(receipt_path);sources=read(HERE/"source_candidates.json")
    control_paths={"freeze":HERE/"freeze.json","receipt":receipt_path,"sources":HERE/"source_candidates.json","core_receipt":CORE/"run_receipt.json","before":HERE/"before_source_manifest.json"}
    control_sha={key:sha(path) for key,path in control_paths.items()}
    errors=[];nchecks=0
    def check(condition,label,**details):
        nonlocal nchecks
        nchecks+=1
        if not condition:errors.append({"check":label,**details})
        return bool(condition)
    rows=sources["photos"];by_id={r["id"]:r for r in rows};records=receipt["photos"]
    core=read(CORE/"run_receipt.json");core_by_id={r["id"]:r for r in core["photos"]}
    check(len(rows)==len(by_id)==24 and len({r["raw_sha256"] for r in rows})==24,"24 unique RAW baseline sources")
    check(len(records)==len({r["id"] for r in records})==24 and {r["id"] for r in records}==set(by_id),"24 trial source IDs")
    check(receipt["photo_count"]==24 and receipt["native_output_count"]==312 and set(receipt["route_order"])==ROUTES,"312 outputs/13 route schema")
    check(receipt["freeze_sha256"]==control_sha["freeze"] and receipt["all_frozen_files_unchanged"] is True,"trial freeze binding")
    check(sources==read(CORE/"source_candidates.json"),"trial source manifest exact core identity")
    # Independently verify training membership before opening any RAW bytes.
    refs=sources["split_manifests"]
    expected_refs={"data/processed/splits.json","data/processed/model_vnext/splits.json",*{p.relative_to(ROOT).as_posix() for p in (ROOT/"artifacts/experiments/model_vnext").glob("*/split_manifest.json")}}
    check(len(refs)==13 and {r["path"] for r in refs}==expected_refs,"all13 training split references")
    intersection=None;split_valid=True
    for ref in refs:
        path=local(ROOT,ref["path"]);actual=sha(path)
        split_valid=check(actual==ref["sha256"]==frozen["files"].get(ref["path"]),"split hash frozen",path=ref["path"]) and split_valid
        groups=read(path)["splits"];train={s.lower() for s in groups["train"]};other={s.lower() for k,vs in groups.items() if k!="train" for s in vs}
        split_valid=check(not train.intersection(other),"split train/nontrain disjoint",path=ref["path"]) and split_valid
        intersection=train if intersection is None else intersection&train
    check(len(intersection or [])==sources["strict_train_intersection_count"],"strict training intersection count")
    authorized={}
    for row in rows:
        raw=local(ROOT,row["raw_path"]);base=local(ROOT,row["path"])
        valid=split_valid and row["split"]=="train" and row["raw_id"].lower() in intersection and raw.name.lower()==row["raw_id"].lower() and raw.parent==(ROOT/"data/raw/dngs").resolve() and raw.suffix.lower()==".dng" and base.is_relative_to(CORE/"baselines")
        if check(valid,"RAW training/root/baseline mapping",id=row["id"]):authorized[row["id"]]=(raw,base)
    allowed_data={p for pair in authorized.values() for p in pair}
    for row in rows:
        if row["id"] in authorized and row.get("cache_path"):
            cache=local(ROOT,row["cache_path"])
            if cache.parent==(ROOT/"data/processed/images").resolve() and cache.stem==Path(row["raw_id"]).stem:allowed_data.add(cache)
    def manifest_hashes(mapping,label):
        values=[]
        for name,expected in mapping.items():
            try:
                path=local(ROOT,name)
                if name.startswith("data/") and path not in allowed_data and path.suffix.lower() not in (".json",".npz",".txt",".md"):
                    check(False,label+" refused unselected photo",path=name);continue
                actual=sha(path);ok=check(actual==expected,label+" SHA256",path=name,actual=actual,expected=expected)
                values.append({"path":name,"sha256":actual,"matches":ok})
            except Exception:check(False,label+" exception",path=name,traceback=traceback.format_exc())
        return values
    frozen_start=manifest_hashes(frozen["files"],"freeze before")
    before=read(control_paths["before"]);protected_start=manifest_hashes(before,"production before")
    asset_manifest=read(CORE/"assets/manifest.json");tables={};asset_proof=[]
    for asset in asset_manifest["assets"]:
        if asset["id"] not in ("kodak_portra_400","fuji_400h"):continue
        path=local(CORE/"assets",asset["local_path"]);digest=sha(path)
        check(digest==asset["sha256"],"LUT reference exact asset SHA",asset=asset["id"])
        tables[asset["id"]]=load_table(path);asset_proof.append({"id":asset["id"],"sha256":digest})
    reports=[];native_count=crop_count=preview_count=reused_count=tech_crop_count=lut_crop_count=0
    for rec in records:
        pid=rec["id"];report={"id":pid,"outputs":[]};reports.append(report)
        if pid not in authorized:continue
        row=by_id[pid];raw_path,base_path=authorized[pid]
        try:
            raw_hash,base_hash=sha(raw_path),sha(base_path)
            check(raw_hash==row["raw_sha256"] and base_hash==row["sha256"],"RAW/base source hashes",id=pid)
            with Image.open(base_path) as image:
                check(image.format=="PNG" and image.mode=="RGB" and image.info.get("srgb")==0,"baseline native sRGB PNG",id=pid)
                source=np.asarray(image).copy()
            size=[source.shape[1],source.shape[0]];source_hash=pixel_sha(source);core_rec=core_by_id[pid]
            check(rec["source_kind"]=="raw_baseline" and rec["raw_path"]==row["raw_path"] and rec["raw_sha256"]==raw_hash and rec["source_path"]==row["path"] and rec["source_sha256"]==base_hash and rec["decoded_pixel_sha256"]==source_hash==core_rec["decoded_pixel_sha256"] and rec["size"]==size,"trial exact RAW baseline source identity",id=pid)
            check(read(HERE/"results"/pid/"record.json")==rec,"trial individual/aggregate record identity",id=pid)
            check(len(rec["outputs"])==len({r["route"] for r in rec["outputs"]})==13 and {r["route"] for r in rec["outputs"]}==ROUTES,"13 exact trial routes",id=pid)
            box=rec["roi_box"];l,t,r,b=box;roi=source[t:b,l:r]
            check(box==core_rec["roi_box"] and roi.shape==(512,512,3),"frozen core same native ROI",id=pid)
            stats,requested,auto_dose=literal_policy(source)
            expected_doses={"auto":auto_dose,"balanced":1.,"mood":.30}
            plans=rec["technical_plans"];technical_crops={};technical_hashes={}
            byroute={x["route"]:x for x in rec["outputs"]}
            for mode in ("auto","balanced","mood"):
                plan=plans[mode];dose=expected_doses[mode]
                check(plan["version"]==rec["technical_version"]=="technical-base-v1.0.1" and plan["mode"]==mode and plan["normalized_evidence"] is None,"technical fixed version/mode/no recognizer",id=pid,mode=mode)
                check(plan["source"]=={"sha256":source_hash,"size":size} and plan["tone_plan"]["source"]==plan["source"],"technical plan exact source binding",id=pid,mode=mode)
                check(plan["source_stats"]==stats and plan["dose"]==dose and plan["requested_dose"]==(requested if mode=="auto" else dose),"independent source policy/stats/dose",id=pid,mode=mode)
                expected_curve={"x":X.tolist(),"y":[float(x+dose*(y-x)) for x,y in zip(X,Y)],"interpolation":"piecewise-linear"}
                check(plan["tone_plan"]["curve"]==expected_curve and plan["max_encoded_rgb_gain"]==1.4,"literal fixed technical curve",id=pid,mode=mode)
                technical_crops[mode]=literal_technical(roi,dose)
            for output in rec["outputs"]:
                route=output["route"];oreport={"route":route};report["outputs"].append(oreport)
                try:
                    opaths={}
                    for key,suffix in (("native_path",".png"),("crop_path",".crop.png"),("preview_path",".preview.jpg")):
                        if not check(output[key]==f"results/{pid}/{route}{suffix}","output path scope",id=pid,route=route,key=key):raise ValueError("Unexpected path")
                        opaths[key]=local(HERE,output[key])
                    file_hash=sha(opaths["native_path"])
                    check(file_hash==output["file_sha256"],"native file SHA256",id=pid,route=route)
                    with opaths["native_path"].open("rb") as stream:header=stream.read(29)
                    check(header[:8]==b"\x89PNG\r\n\x1a\n" and header[12:16]==b"IHDR" and header[24:26]==bytes((8,2)),"native PNG truecolor8 header",id=pid,route=route)
                    with Image.open(opaths["native_path"]) as image:
                        check(image.format=="PNG" and image.mode=="RGB" and list(image.size)==size and image.info.get("srgb")==0,"native PNG mode/dim/sRGB",id=pid,route=route)
                        pixels=np.asarray(image)
                        check(pixels.dtype==np.uint8 and pixels.shape==source.shape,"native dtype/shape",id=pid,route=route)
                        phash=pixel_sha(pixels);check(phash==output["pixel_sha256"],"native decoded pixel SHA256",id=pid,route=route)
                        endpoint=counts(source,pixels);check(endpoint==output["endpoint_counts"],"independent endpoint counts",id=pid,route=route)
                        for flag in ("native_dimensions_verified","png_exact_roundtrip","srgb_marker"):check(output.get(flag) is True,"native render metadata",id=pid,route=route,flag=flag)
                        with Image.open(opaths["crop_path"]) as crop:
                            cropped=np.asarray(crop).copy()
                            check(crop.format=="PNG" and crop.mode=="RGB" and crop.size==(512,512) and crop.info.get("srgb")==0 and np.array_equal(cropped,pixels[t:b,l:r]),"native crop exact pixels/PNG/sRGB",id=pid,route=route)
                        crop_count+=1
                        if route in REUSED:
                            old=next(x for x in core_rec["outputs"] if x["route"]==route)
                            check(output.get("reused_from_core") is True,"reused control flag",id=pid,route=route)
                            for key in opaths:check(sha(opaths[key])==sha(local(CORE,old[key])),"core control byte identity",id=pid,route=route,key=key)
                            check(phash==old["pixel_sha256"] and output["metadata"]==old["metadata"],"core control pixel/metadata identity",id=pid,route=route)
                            reused_count+=1
                        else:check(output.get("reused_from_core") is False,"new-route generation flag",id=pid,route=route)
                        if route.startswith("technical_"):
                            mode=route.removeprefix("technical_");meta=output["metadata"]
                            check(meta["technical_plan"]==plans[mode] and meta["technical"]["plan_sha256"]==plan_sha(plans[mode]) and meta["technical"]["source_sha256"]==source_hash and meta["technical"]["output_sha256"]==phash and meta["technical"]["strength"]==1.,"technical native plan/output binding",id=pid,route=route)
                            check(np.array_equal(cropped,technical_crops[mode]),"independent literal technical crop exact",id=pid,route=route)
                            check(bounded_gain(source,pixels),"technical bounded gain with quantization/no dimming",id=pid,route=route)
                            technical_hashes[mode]=phash;tech_crop_count+=1
                        if route in ("balanced_portra400_70","balanced_fuji400h_70","auto_portra400_70"):
                            mode="auto" if route.startswith("auto_") else "balanced";aid="fuji_400h" if "fuji" in route else "kodak_portra_400";meta=output["metadata"]
                            check(meta["technical_plan"]==plans[mode] and meta["technical_pixel_sha256"]==technical_hashes[mode] and meta["asset"]==aid and meta["technical_strength"]==1. and meta["style_strength"]==.7,"combined LUT exact technical endpoint binding",id=pid,route=route)
                            reference=independent_lut_reference(technical_crops[mode],tables[aid]);difference=np.abs(cropped.astype(np.int16)-reference.astype(np.int16))
                            # Reference uses float64 independent corner summation;
                            # production uses staged float32. Near .5-code ties
                            # can quantize to adjacent codes; expose every count.
                            check(int(difference.max())<=1,"combined LUT independent float64 reference within one quantization code",id=pid,route=route,max_abs=int(difference.max()))
                            oreport["independent_lut_reference"]={"max_abs_code":int(difference.max()),"different_channel_values":int(np.count_nonzero(difference)),"exact":bool(not np.any(difference)),"meaning":"float64 eight-corner diagnostic versus staged float32; adjacent half-tie quantization differences explicitly retained"};lut_crop_count+=1
                        if route=="balanced_teal_70":
                            meta=output["metadata"];composed=meta["compose"]
                            check(meta["technical_plan"]==plans["balanced"] and composed["technical_base_sha256"]==technical_hashes["balanced"]==composed["base_sha256"] and composed["technical_version"]==rec["technical_version"] and composed["technical_strength"]==1. and composed["style_strength"]==.7 and composed["source_sha256"]==source_hash and composed["output_sha256"]==phash and composed["preset"]=="teal_orange","old teal composition/source/technical/output binding",id=pid)
                        oreport.update({"file_sha256":file_hash,"pixel_sha256":phash,"endpoint_counts":endpoint});del pixels,cropped
                    with Image.open(opaths["preview_path"]) as preview:
                        pw,ph=preview.size;scale=min(1.,1280/max(size));icc=preview.info.get("icc_profile")
                        srgb=bool(icc) and "srgb" in ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).lower()
                        check(preview.format=="JPEG" and preview.mode=="RGB" and max(pw,ph)<=1280 and abs(pw-size[0]*scale)<=1 and abs(ph-size[1]*scale)<=1 and srgb,"preview size/aspect/no-upsample/sRGB",id=pid,route=route)
                        preview.load();preview_count+=1
                    native_count+=1
                except Exception:check(False,"output audit exception",id=pid,route=route,traceback=traceback.format_exc())
            check(sha(raw_path)==raw_hash==row["raw_sha256"] and sha(base_path)==base_hash==row["sha256"],"RAW/base source unchanged after photo",id=pid)
            report["technical_doses"]=expected_doses
            del source
            print("AUDITED",pid,len(report["outputs"]),flush=True)
        except Exception:check(False,"photo audit exception",id=pid,traceback=traceback.format_exc())
    check(native_count==crop_count==preview_count==312,"all312 native/crop/preview audited",native=native_count,crop=crop_count,preview=preview_count)
    check(reused_count==144 and tech_crop_count==72 and lut_crop_count==72,"all reused/technical/LUT-reference checks covered",reused=reused_count,technical=tech_crop_count,lut=lut_crop_count)
    frozen_end=manifest_hashes(frozen["files"],"freeze after");protected_end=manifest_hashes(before,"production after")
    for key,path in control_paths.items():check(sha(path)==control_sha[key],"audit control unchanged",control=key)
    return {"status":"passed" if not errors else "failed","created_utc":datetime.now(timezone.utc).isoformat(),"audit_script_sha256":sha(Path(__file__)),"control_sha256":control_sha,"scope":"same24 RAW training/development sources; not user preference or heldout acceptance","independence":"No renderer/technical/style/LUT implementation imports; literal source-policy and technical crop reconstruction; independent float64 eight-corner LUT crop diagnostic; source/metadata/full-file/endpoint audit","checks":nchecks,"photo_count":len(reports),"native_outputs_checked":native_count,"crop_outputs_checked":crop_count,"preview_outputs_checked":preview_count,"reused_native_outputs_checked":reused_count,"literal_technical_crops_checked":tech_crop_count,"independent_lut_reference_crops_checked":lut_crop_count,"freeze_before":frozen_start,"freeze_after":frozen_end,"production_before":protected_start,"production_after":protected_end,"asset_reference_provenance":asset_proof,"photos":reports,"failures":errors,"elapsed_seconds":time.perf_counter()-started}


if __name__=="__main__":
    try:result=run()
    except Exception:result={"status":"failed","created_utc":datetime.now(timezone.utc).isoformat(),"failures":[{"traceback":traceback.format_exc()}]}
    folder=HERE/"independent_audit_attempts";folder.mkdir(exist_ok=True)
    attempt=folder/f"audit-{time.time_ns()}.json";encoded=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    attempt.write_text(encoded);(HERE/"independent_native_audit.json").write_text(encoded)
    print(json.dumps({"status":result["status"],"checks":result.get("checks",0),"native":result.get("native_outputs_checked",0),"failures":len(result["failures"]),"attempt":str(attempt.relative_to(HERE))}))
    sys.exit(0 if result["status"]=="passed" else 1)
