"""Build the local multi-photo comparison wall, without changing image pixels.

Usage: python3 artifacts/experiments/style_recipe_v2_scene/build_gallery.py
The receipt, source manifest and LUT manifest are inputs. Route order is taken from the receipt and checked against the 12 frozen
trial routes. Only saved outputs are displayed; this page never renders pixels. Optional reviews/protocols are linked when present.
--root and --output allow schema/build checks against a separate fixture.
"""

from __future__ import annotations

import argparse
import hashlib
from html import unescape
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import quote, urlsplit


HERE = Path(__file__).resolve().parent
ROUTE_NAMES = {
    "original": "基础显影（未套风格）",
    "old_warm_film_70": "现有暖胶片 · 70%",
    "old_clean_film_70": "现有清透胶片 · 70%",
    "old_teal_orange_70": "现有青橙电影 · 70%",
    "kodak_portra_400_70": "仅换色 · Portra 400 · 70%",
    "fuji_400h_70": "仅换色 · Fuji 400H · 70%",
    "technical_auto": "第一轮自动明暗",
    "auto_portra400_70": "第一轮自动明暗 + Portra 400 · 70%",
    "scene_technical_auto": "场景版自动明暗",
    "scene_portra400_70": "场景版明暗 + Portra 400 · 70%",
    "scene_fuji400h_70": "场景版明暗 + Fuji 400H · 70%",
    "scene_teal_70": "场景版明暗 + 现有青橙 · 70%",
}
CATEGORIES = {
    "indoor_city": "室内 · 城市",
    "landscape_plants": "风景 · 绿植",
    "portrait_skin": "人像 · 肤色",
    "urban_daily": "城市 · 日常",
    "landscape_flatlight": "风景 · 阴天",
    "indoor_mixedlight": "室内 · 混合光",
    "backlight_highcontrast": "逆光 · 高反差",
    "sunset_warmintent": "夕照 · 暖色",
    "night_dimintent": "夜景 · 暗调",
}


class TextOnly(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def plain_text(value):
    parser = TextOnly()
    parser.feed(str(value or ""))
    return unescape(" ".join(parser.parts)).strip()


def external_url(value):
    value = str(value or "")
    parsed = urlsplit(value)
    return value if parsed.scheme in ("http", "https") and parsed.netloc else None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def local_url(root, value):
    """Only relative file references; local symlinks permit reusing v1 images."""
    value = str(value)
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError("Non-local gallery path: " + value)
    if not (root / path).is_file():
        raise ValueError("Missing gallery file: " + str(root / path))
    return quote(path.as_posix(), safe="/")


def build_payload(root, expected_count=None):
    root = Path(root).resolve()
    receipt_path = root / "run_receipt.json"
    if not receipt_path.is_file():
        raise ValueError("run_receipt.json is not ready; finish rendering first")
    receipt = read_json(receipt_path)
    candidates = read_json(root / "source_candidates.json")
    assets = read_json(root / "assets" / "manifest.json")
    photos = receipt["photos"]
    count = len(photos)
    if not count or receipt["photo_count"] != count:
        raise ValueError("Photo count disagrees with receipt")
    if expected_count is not None and count != expected_count:
        raise ValueError(f"Expected {expected_count} photos, found {count}")
    route_order = receipt.get("route_order", list(ROUTE_NAMES))
    if len(route_order) != len(set(route_order)) or set(route_order) != set(ROUTE_NAMES):
        raise ValueError("Receipt must contain the 12 frozen trial routes exactly once")
    route_count = len(route_order)
    if receipt["native_output_count"] != count * route_count:
        raise ValueError("Native output count must equal photos × trial route count")
    if len({p["id"] for p in photos}) != count:
        raise ValueError("Duplicate receipt photo IDs")
    sources = candidates["photos"]
    if len({p["id"] for p in sources}) != len(sources):
        raise ValueError("Duplicate source photo IDs")
    source_by_id = {source["id"]: source for source in sources}
    # v2's source manifest explicitly records the first v1_count entries as the
    # reused first-round set. Do not infer novelty from reused_dev: additions
    # are also development photos, some seen in other historical experiments.
    v1_count = candidates.get("v1_count")
    v1_ids = {row["id"] for row in sources[:v1_count]} if isinstance(v1_count, int) and 0 <= v1_count <= len(sources) else set()
    display_photos = []
    for photo in photos:
        source = source_by_id[photo["id"]]
        if source.get("sha256") and source["sha256"] != photo["source_sha256"]:
            raise ValueError("Source hash disagrees with receipt: " + photo["id"])
        category = photo["category"]
        if source.get("category") and source["category"] != category:
            raise ValueError("Source category disagrees with receipt: " + photo["id"])
        size = photo["size"]
        roi = photo["roi_box"]
        if len(size) != 2 or any(not isinstance(n, int) or n <= 0 for n in size):
            raise ValueError("Invalid native size: " + photo["id"])
        if len(roi) != 4 or not (0 <= roi[0] < roi[2] <= size[0] and 0 <= roi[1] < roi[3] <= size[1]):
            raise ValueError("Invalid crop coordinates: " + photo["id"])
        rows = photo["outputs"]
        by_route = {row["route"]: row for row in rows}
        if len(rows) != route_count or set(by_route) != set(route_order):
            raise ValueError("Photo does not contain all unique trial routes: " + photo["id"])
        outputs = {
            route: {
                key: local_url(root, row[key])
                for key in ("native_path", "preview_path", "crop_path")
            }
            for route, row in by_route.items()
        }
        category_label = plain_text(source.get("category_label") or photo.get("category_label") or CATEGORIES.get(category, category))
        title = plain_text(source.get("display_title") or source.get("subject_zh") or source.get("title") or photo["id"])
        source_kind = str(source.get("source_kind") or photo.get("source_kind") or "published_photo")
        raw_baseline = source_kind in {"raw_baseline", "raw_base", "raw_development", "raw_base_development", "raw_base_develop"}
        base_label = plain_text(source.get("base_label") or photo.get("base_label") or (
            "基础显影（未套风格）" if raw_baseline else "来源图（可能已调色）"
        ))
        display_photos.append({
            "id": photo["id"],
            "category": category,
            "category_label": category_label,
            "title": title,
            "batch_label": plain_text(source.get("gallery_batch_label") or photo.get("gallery_batch_label")),
            "reused_v1": photo["id"] in v1_ids,
            "low_resolution_reference": source.get("recommendation") == "conditional_preview_only",
            "source_kind": source_kind,
            "raw_baseline": raw_baseline,
            "base_label": base_label,
            "size": size,
            "roi_box": roi,
            "roi_reason": plain_text(photo.get("roi_reason")),
            "source_sha256": photo["source_sha256"],
            "outputs": outputs,
            "source": {
                "title": plain_text(source.get("title") or title),
                "artist": plain_text(source.get("artist") or source.get("author")),
                "attribution": plain_text(source.get("attribution")),
                "platform": plain_text(source.get("source_platform")),
                "page_url": external_url(source.get("page_url")),
                "license": plain_text(source.get("license")),
                "license_url": external_url(source.get("license_url")),
                "uncertainty": plain_text(source.get("source_rendering_uncertainty") or source.get("source_processing_uncertainty")),
            },
        })
    category_names = {photo["category"]: photo["category_label"] for photo in display_photos}
    ordered_categories = [key for key in CATEGORIES if key in category_names]
    ordered_categories += [key for key in category_names if key not in CATEGORIES]
    # Display order interleaves scenes and puts additions ahead of first-round
    # examples within each scene. The receipt/source order is never modified.
    groups = {
        key: sorted(
            [photo for photo in display_photos if photo["category"] == key],
            key=lambda photo: photo["reused_v1"],
        ) for key in ordered_categories
    }
    presentation_order = []
    for index in range(max(len(group) for group in groups.values())):
        for key in ordered_categories:
            if index < len(groups[key]):
                presentation_order.append(groups[key][index]["id"])
    def load_review(name):
        review_path = root / name
        if not review_path.is_file():
            return {}
        review = read_json(review_path)
        review_rows = review.get("records", review.get("reviews", review.get("photos", []))) if isinstance(review, dict) else review if isinstance(review, list) else []
        by_id = {}
        for row in review_rows:
            if not isinstance(row, dict):
                continue
            photo_id = row.get("id", row.get("source_id", row.get("photo_id")))
            if photo_id:
                by_id[photo_id] = {
                    "notes": plain_text(row.get("notes") or row.get("note_zh") or row.get("overall_preference") or row.get("judgment") or row.get("conclusion")),
                    "preferred_routes": [route for route in row.get("preferred_routes", []) if route in ROUTE_NAMES],
                }
        return by_id
    reviews = load_review("root_visual_review.json")
    second_reviews = load_review("independent_visual_review.json")
    provenance = []
    for name, label in (
        ("run_receipt.json", "输出记录"),
        ("baseline_receipt.json", "RAW 基础显影记录"),
        ("source_candidates_raw.json", "RAW 底片及训练划分"),
        ("source_candidates.json", "照片来源清单"),
        ("assets/manifest.json", "LUT 来源清单"),
        ("assets/PROVENANCE.md", "LUT 署名与许可"),
        ("licenses/LicenseAdobe.txt", "FiveK Adobe 研究使用条款"),
        ("licenses/LicenseAdobeMIT.txt", "FiveK Adobe/MIT 研究使用条款"),
        ("PROTOCOL.md", "对比方法"),
        ("PROTOCOL_CLARIFICATION.md", "LUT 非品牌官方认证说明"),
        ("freeze.json", "固定输入记录"),
        ("independent_native_audit.json", "独立完整性检查"),
        ("audit_summary.json", "完整性与端点统计摘要"),
        ("render_trial.py", "场景版固定流程"),
        ("scene_summary.json", "逐图场景与剂量记录"),
        ("root_visual_review.json", "助理检查记录"),
        ("independent_visual_review.json", "第二助理意见"),
        ("REPORT.zh-CN.md", "结果说明"),
    ):
        if (root / name).is_file():
            provenance.append({"label": label, "url": local_url(root, name)})
    return {
        "photos": display_photos,
        "presentation_order": presentation_order,
        "route_names": ROUTE_NAMES,
        "route_order": route_order,
        "route_count": route_count,
        "categories": [{"id": key, "label": category_names[key]} for key in ordered_categories],
        "photo_count": count,
        "native_output_count": receipt["native_output_count"],
        "low_resolution_reference_count": sum(photo["low_resolution_reference"] for photo in display_photos),
        "raw_baseline_count": sum(photo["raw_baseline"] for photo in display_photos),
        "receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
        "all_frozen_files_unchanged": receipt.get("all_frozen_files_unchanged"),
        "lut_repository": external_url(assets.get("repository")),
        "lut_commit": plain_text(assets.get("pinned_commit")),
        "lut_author": plain_text(assets.get("author")),
        "lut_license": plain_text(assets.get("license")),
        "lut_license_url": external_url(assets.get("license_url")),
        "limitations": [plain_text(x) for x in candidates.get("limitations", [])],
        "reviews": reviews,
        "second_reviews": second_reviews,
        "provenance": provenance,
    }


def build(root=HERE, output=None, expected_count=None):
    root = Path(root).resolve()
    payload = build_payload(root, expected_count=expected_count)
    output = Path(output).resolve() if output else root / "index.html"
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    output.write_text(HTML.replace("__GALLERY_DATA__", encoded), encoding="utf-8")
    print(f"Gallery ready: {output}")
    print(f"{payload['photo_count']} photos / {payload['route_count']} routes / {payload['native_output_count']} native PNGs; image pixels unchanged")
    return payload


HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<meta name="referrer" content="no-referrer">
<title>ShotSense · 场景明暗与三种风格</title>
<style>
:root{color-scheme:light;font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-synthesis:none;color:#242424;background:#f5f5f5;line-height:1.55;--border:#dcdcdc;--muted:#686868;--accent:#2b4f6a}
*{box-sizing:border-box}body{margin:0}button,select{font:inherit;color:inherit}button,select,a{touch-action:manipulation}button,select{min-height:42px;border:1px solid #c9c9c9;border-radius:7px;background:#fff}button{cursor:pointer;padding:7px 13px}button:hover:not(:disabled){background:#ededed}button:disabled{opacity:.4;cursor:default}button:focus-visible,select:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #7c9ab1;outline-offset:3px}a{color:var(--accent);text-underline-offset:3px}select{max-width:100%;width:100%;padding:8px 30px 8px 9px;font-size:14px}main{max-width:1840px;margin:auto;padding:26px 28px 48px}header{display:flex;justify-content:space-between;gap:24px;align-items:flex-start;margin-bottom:23px}h1{font-size:clamp(25px,3vw,35px);letter-spacing:-.035em;line-height:1.25;margin:5px 0 10px}h2{font-size:19px;margin:0 0 12px}p{margin:7px 0}.eyebrow{font-weight:700;font-size:11px;letter-spacing:.13em;color:#555}.muted{font-size:13px;color:var(--muted)}.counts{display:flex;gap:24px;white-space:nowrap}.counts strong{font-size:29px;line-height:1.2;display:block}.counts span{font-size:12px;color:var(--muted)}.toolbar{position:sticky;top:0;z-index:5;padding:15px;background:rgba(250,250,250,.98);border:1px solid var(--border);border-radius:10px;box-shadow:0 3px 10px #00000008}.fields{display:grid;grid-template-columns:minmax(140px,.85fr) minmax(210px,1.2fr) minmax(280px,1.5fr) minmax(130px,.6fr);gap:12px;align-items:end}.field{display:block;color:#555;font-size:12px;font-weight:650;min-width:0}.field select{display:block;margin-top:5px;color:#222;font-weight:400}.toggle{display:flex;border:1px solid #c9c9c9;border-radius:7px;overflow:hidden;margin-top:5px}.toggle button{border:0;border-radius:0;min-width:62px}.toggle button+button{border-left:1px solid #c9c9c9}.toggle button[aria-pressed="true"]{background:#2b2b2b;color:#fff}.toolbar-bottom{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;margin-top:12px}.mode-buttons,.pager,.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.mode-buttons button[aria-pressed="true"]{background:#2b2b2b;color:white;border-color:#2b2b2b}.pager{justify-content:center;font-size:13px;color:var(--muted)}.pager select{width:auto;min-width:90px}.wall-status{margin:18px 1px 13px;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#555;font-size:13px}.wall{display:grid;gap:18px}.photo-row{border:1px solid var(--border);border-radius:10px;background:#fff;overflow:hidden}.photo-header{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:10px 14px;font-size:13px}.photo-title{font-weight:650;display:block;overflow-wrap:anywhere}.photo-subtitle{font-size:11px;color:var(--muted);display:block;margin-top:2px}.photo-header .open-photo{min-height:35px;font-size:12px;white-space:nowrap}.triptych{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;background:var(--border)}.wall-cell{background:#fafafa;min-width:0;margin:0}.wall-cell figcaption{padding:8px 12px;font-size:12px;background:#fff;overflow-wrap:anywhere}.wall-cell figcaption strong{font-weight:650}.image-button{display:flex;padding:7px;width:100%;height:clamp(220px,23vw,335px);align-items:center;justify-content:center;background:#e9e9e9;border:0;border-radius:0}.image-button img{display:block;width:100%;height:100%;object-fit:contain}.image-button:hover{background:#dedede!important}.source-line{font-size:11px;padding:7px 14px;color:var(--muted);display:flex;gap:6px;flex-wrap:wrap}.source-line a{color:inherit}.page-bottom{margin:24px 0}.empty{padding:60px;text-align:center;color:var(--muted)}.focus-header{display:flex;align-items:center;justify-content:space-between;gap:15px;flex-wrap:wrap;margin:22px 0 14px}.focus-title{font-size:17px;font-weight:650;overflow-wrap:anywhere}.focus-subtitle{font-size:12px;color:var(--muted);margin-top:4px}.view-controls{display:flex;gap:10px;align-items:end;flex-wrap:wrap;margin:13px 0}.view-controls .field{min-width:200px}.comparison{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:15px}.panel{background:#fff;border:1px solid var(--border);border-radius:10px;overflow:hidden;min-width:0}.panel-top{padding:12px 14px}.panel-label{font-size:11px;color:var(--muted);margin-bottom:5px}.focus-frame{height:min(70vh,760px);min-height:320px;background:#e9e9e9;display:flex;align-items:center;justify-content:center;overflow:auto;padding:12px}.focus-frame img{display:block;max-width:100%;max-height:100%;width:auto;height:auto;object-fit:contain}.focus-frame.crop{height:544px;min-height:544px;justify-content:flex-start}.focus-frame.crop img{max-width:none;max-height:none;flex-shrink:0;margin:auto;image-rendering:auto}.panel-bottom{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;padding:10px 14px;font-size:12px}.section{background:#fff;border:1px solid var(--border);border-radius:10px;padding:19px;margin-top:20px}.section summary{font-size:15px;font-weight:650;cursor:pointer}.section summary+.inside{margin-top:15px}.thumbs{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:10px;margin-top:17px}.thumb{width:100%;padding:0;border:1px solid var(--border);overflow:hidden;background:#e9e9e9;text-align:left;min-width:0;min-height:0}.thumb[aria-pressed="true"]{outline:2px solid #353535;outline-offset:1px}.thumb img{display:block;width:100%;height:130px;object-fit:contain}.thumb span{display:block;background:#fff;padding:8px;min-height:53px;font-size:11px;overflow-wrap:anywhere}.notes{font-size:13px;white-space:pre-wrap}.attribution{font-size:13px;overflow-wrap:anywhere}.attribution p{margin:8px 0}.facts{font-size:13px;color:#555}.facts li{margin:6px 0}.provenance{display:flex;gap:15px;flex-wrap:wrap;font-size:12px;margin:15px 0}.mono{font-size:11px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere}.source-list{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:16px}.source-credit{padding:13px;background:#f7f7f7;border-radius:7px;font-size:12px;min-width:0;overflow-wrap:anywhere}.source-credit p{margin:4px 0}.source-credit .credit-title{font-weight:650}.footer{font-size:12px;color:var(--muted);margin-top:24px}.hidden{display:none!important}.sr-only{position:absolute;width:1px;height:1px;padding:0;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
@media(min-width:1700px){.image-button{height:340px}}@media(max-width:1200px){main{padding:22px 17px}.fields{grid-template-columns:1fr 1.2fr 1.5fr}.size-field{grid-column:auto}.toolbar{position:relative}.thumbs{grid-template-columns:repeat(4,minmax(0,1fr))}.source-list{grid-template-columns:repeat(2,minmax(0,1fr))}.image-button{height:260px}}
@media(max-width:760px){main{padding:20px 10px}header{display:block}.counts{margin-top:19px;gap:24px}.fields{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.new-field{grid-column:1/-1}.size-field{grid-column:auto}.toolbar{padding:12px}.toolbar-bottom{align-items:flex-start}.triptych{min-width:620px}.photo-row{overflow:auto}.photo-header{position:sticky;left:0;max-width:calc(100vw - 24px)}.source-line{position:sticky;left:0;max-width:calc(100vw - 24px)}.wall-cell figcaption{font-size:11px;padding:7px 9px}.image-button{height:230px}.comparison{grid-template-columns:1fr}.focus-frame{height:60vh;min-height:300px}.focus-header{align-items:flex-start}.thumbs{grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}.thumb img{height:110px}.thumb span{padding:6px;font-size:10px}.source-list{grid-template-columns:1fr}.section{padding:15px}.wall-status{font-size:12px}.mobile-hint{display:block!important}}
</style>
</head>
<body><main>
<header><div><div class="eyebrow">SHOTSENSE / READABILITY + STYLE</div><h1>保留氛围，再选择风格</h1><p class="muted">每行同一张 RAW：基础显影、对照版本、当前候选。连续查看普通照片与困难照片，既看改善，也看代价。</p><p id="sourceKindNote" class="muted"></p><p class="muted">场景版在同一明暗规则中加入已有的图像识别结果，限制部分夜景、夕照和不确定情况；它仍可能误判，也尚未解决严重暗脸和偏黄。页面切换展示已保存图片。</p><p id="resolutionNote" class="muted"></p></div><div class="counts"><div><strong id="photoCount"></strong><span>张 RAW 底片</span></div><div><strong id="routeCount"></strong><span>种版本 / 张</span></div><div><strong id="outputCount"></strong><span>份原尺寸 PNG</span></div></div></header>
<section class="toolbar" aria-label="多图对照设置">
<div class="fields">
<label class="field">看哪些场景<select id="scene"></select></label>
<label class="field">中间对照<select id="oldRoute"></select></label>
<label class="field new-field">改良版本 · 同时查看所有照片<select id="newRoute"></select></label>
<label class="field size-field">每页照片数<select id="perPage"><option value="12">12 张</option><option value="6">6 张</option></select></label>
</div>
<div class="toolbar-bottom"><div class="mode-buttons" role="group" aria-label="查看模式"><button id="wallMode" type="button" aria-pressed="true">多图对照墙</button><button id="focusMode" type="button" aria-pressed="false">单张放大</button></div><div id="topPager" class="pager" aria-label="照片分页"></div></div>
</section>
<div id="wallView"><div class="wall-status"><span id="wallStatus" aria-live="polite"></span><span>基础显影 / 中间对照 / 当前候选 · 每行固定顺序</span></div><p class="muted mobile-hint hidden">小屏可横向滚动每行，同时保留三列对照；点击图片可打开大图。</p><div id="wall" class="wall"></div><div id="bottomPager" class="pager page-bottom" aria-label="底部分页"></div></div>
<div id="focusView" class="hidden">
<div class="focus-header"><div><div id="focusTitle" class="focus-title"></div><div id="focusSubtitle" class="focus-subtitle"></div></div><div class="row"><button id="previousPhoto" type="button">← 上一张</button><span id="focusPosition" class="muted"></span><button id="nextPhoto" type="button">下一张 →</button><button id="backToWall" type="button">返回对照墙</button></div></div>
<div class="view-controls"><label class="field">查看范围<select id="view"><option value="preview">全图 · 统一预览</option><option value="crop">原生细节 · 同一局部</option></select></label><button id="originalPair" type="button">基础显影 ↔ 改良版本</button><button id="stylePair" type="button">中间对照 ↔ 当前候选</button><button id="swap" type="button">交换左右 ⇄</button></div>
<div class="comparison">
<section class="panel"><div class="panel-top"><div class="panel-label">左侧版本</div><label class="sr-only" for="leftRoute">左侧处理路线</label><select id="leftRoute"></select></div><div id="leftFrame" class="focus-frame"><img id="leftImage" alt=""></div><div class="panel-bottom"><a id="leftNative" target="_blank" rel="noopener">打开原尺寸 PNG ↗</a><span id="leftSize"></span></div></section>
<section class="panel"><div class="panel-top"><div class="panel-label">右侧版本</div><label class="sr-only" for="rightRoute">右侧处理路线</label><select id="rightRoute"></select></div><div id="rightFrame" class="focus-frame"><img id="rightImage" alt=""></div><div class="panel-bottom"><a id="rightNative" target="_blank" rel="noopener">打开原尺寸 PNG ↗</a><span id="rightSize"></span></div></section>
</div><p id="viewHint" class="muted"></p>
<details class="section" open><summary>这张照片的全部 <span id="thumbCount"></span> 个版本 <span class="muted">· 点击放到右侧</span></summary><div id="thumbs" class="thumbs"></div></details>
<details id="reviewSection" class="section hidden"><summary>助理检查记录</summary><div class="inside"><div id="rootReview"><h2>主助理意见</h2><div id="reviewNotes" class="notes"></div><p id="reviewPreference" class="muted"></p></div><div id="secondReview"><h2>第二助理意见</h2><div id="secondReviewNotes" class="notes"></div></div><p class="muted">以上均为可见版本名称的助理主观开发复核；不是用户评审或盲测结果。</p></div></details>
<details class="section attribution"><summary>这张照片的来源与许可</summary><div id="photoCredit" class="inside"></div></details>
</div>
<details class="section"><summary>照片来源与署名 <span id="creditCount" class="muted"></span></summary><p class="muted">仅显示当前场景筛选下的照片；点击放大页还可查看每张照片的完整署名。</p><div id="allCredits" class="source-list"></div></details>
<details class="section facts"><summary>对比说明、LUT 许可与完整记录</summary><div class="inside"><ul id="facts"></ul><div id="lutCredit" class="attribution"></div><div id="provenance" class="provenance"></div><details id="limitationsDetails"><summary>样片选择的局限</summary><ul id="limitations"></ul></details><p id="receiptHash" class="mono"></p></div></details>
<footer class="footer">完全使用本地图片和脚本。中性灰背景；所有图片等比显示，页面不会额外调色或锐化。浏览器缩放和显示器色彩管理可能影响观感。</footer>
</main>
<script id="gallery-data" type="application/json">__GALLERY_DATA__</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('gallery-data').textContent);
const $=id=>document.getElementById(id), names=D.route_names, routes=D.route_order;
const oldRoutes=routes.filter(x=>x.startsWith('old_')||['technical_auto','auto_portra400_70'].includes(x)), newRoutes=routes.filter(x=>x!=='original'&&!x.startsWith('old_'));
const photoById=new Map(D.photos.map(p=>[p.id,p])),galleryPhotos=D.presentation_order.map(id=>photoById.get(id));
const defaults={mode:'wall',scene:'all',old:'old_warm_film_70',new:'scene_portra400_70',page:1,per:12,photo:galleryPhotos[0].id,view:'preview',left:'original',right:'scene_portra400_70'};
let state={...defaults};
function node(tag,text,cls){const e=document.createElement(tag);if(text!==undefined&&text!==null)e.textContent=text;if(cls)e.className=cls;return e}
function link(label,url,cls){const a=node('a',label,cls);a.href=url;a.target='_blank';a.rel='noopener noreferrer';return a}
function option(select,value,label){const o=node('option',label);o.value=value;select.append(o)}
function filtered(){return galleryPhotos.filter(p=>state.scene==='all'||p.category===state.scene)}
function normalize(){
 if(!['wall','focus'].includes(state.mode))state.mode='wall';
 if(state.scene!=='all'&&!D.categories.some(c=>c.id===state.scene))state.scene='all';
 if(!oldRoutes.includes(state.old))state.old=defaults.old;
 if(!newRoutes.includes(state.new))state.new=defaults.new;
 if(!routes.includes(state.left))state.left='original';if(!routes.includes(state.right))state.right=state.new;
 if(!['preview','crop'].includes(state.view))state.view='preview';
 state.per=Number(state.per)===6?6:12;
 const pool=filtered(), pages=Math.max(1,Math.ceil(pool.length/state.per));
 state.page=Math.min(pages,Math.max(1,Math.floor(Number(state.page)||1)));
 if(!pool.some(p=>p.id===state.photo))state.photo=pool[0]?.id||D.photos[0].id;
}
function readHash(){const q=new URLSearchParams(location.hash.slice(1));state={...defaults};for(const k of Object.keys(defaults))if(q.has(k))state[k]=q.get(k);normalize()}
function saveHash(push=false){const q=new URLSearchParams();for(const k of Object.keys(defaults))q.set(k,String(state[k]));const hash='#'+q.toString();if(location.hash!==hash)history[push?'pushState':'replaceState'](null,'',hash)}
function commit(changes,push=false){state={...state,...changes};normalize();saveHash(push);render()}
function setNew(route){commit({new:route,right:route})}
function pager(target){
 const pool=filtered(), pages=Math.max(1,Math.ceil(pool.length/state.per));target.replaceChildren();
 const prev=node('button','← 上一页'),next=node('button','下一页 →');prev.type=next.type='button';prev.disabled=state.page<=1;next.disabled=state.page>=pages;
 prev.onclick=()=>{commit({page:state.page-1});window.scrollTo({top:0,behavior:'smooth'})};next.onclick=()=>{commit({page:state.page+1});window.scrollTo({top:0,behavior:'smooth'})};
 const pick=document.createElement('select');pick.setAttribute('aria-label','跳到第几页');for(let i=1;i<=pages;i++)option(pick,String(i),`${i} / ${pages} 页`);pick.value=String(state.page);pick.onchange=()=>{commit({page:Number(pick.value)});window.scrollTo({top:0,behavior:'smooth'})};
 target.append(prev,pick,next);
}
function shortTitle(p){return p.title.length>55?p.title.slice(0,54)+'…':p.title}
function routeLabel(p,route){return route==='original'?p.base_label:names[route]}
function openPhoto(p,route){commit({mode:'focus',photo:p.id,left:'original',right:route==='original'?state.new:route},true);$('focusTitle').scrollIntoView({block:'start',behavior:'smooth'})}
function sourceLine(p){const e=node('div',null,'source-line');e.append(node('span',p.source.artist||'作者见来源页'));if(p.source.page_url)e.append(link('来源',p.source.page_url));if(p.source.license_url)e.append(link(p.source.license||'许可',p.source.license_url));else if(p.source.license)e.append(node('span',p.source.license));return e}
function renderWall(){
 const pool=filtered(),start=(state.page-1)*state.per,subset=pool.slice(start,start+state.per);$('wall').replaceChildren();
 $('wallStatus').textContent=`${pool.length} 张${state.scene==='all'?' · 全部场景':' · '+D.categories.find(c=>c.id===state.scene).label}；本页 ${subset.length?start+1:0}–${start+subset.length} 张。改良版本：${names[state.new]}`;
 for(const p of subset){
  const article=node('article',null,'photo-row');article.dataset.photo=p.id;
  const head=node('div',null,'photo-header'),title=node('div'),open=node('button','放大对照 ↗','open-photo');open.type='button';open.onclick=()=>openPhoto(p,state.new);
  title.append(node('span',p.category_label+' · '+shortTitle(p),'photo-title'),node('span',p.id+(p.batch_label?' · '+p.batch_label:'')+(p.low_resolution_reference?' · 低分辨率色彩参考 · '+p.size.join(' × ')+' px':''),'photo-subtitle'));head.append(title,open);
  const grid=node('div',null,'triptych');
  for(const [route,label] of [['original','基础显影'],[state.old,'中间对照'],[state.new,'改良版本']]){
   const figure=node('figure',null,'wall-cell'),caption=node('figcaption'),b=node('button',null,'image-button'),img=document.createElement('img');
   caption.append(node('strong',label+' · '),node('span',routeLabel(p,route)));b.type='button';b.setAttribute('aria-label',`${p.category_label} ${p.id}，放大${routeLabel(p,route)}`);b.onclick=()=>openPhoto(p,route);
   img.src=p.outputs[route].preview_path;img.alt=p.category_label+' · '+routeLabel(p,route);img.loading='lazy';img.decoding='async';b.append(img);figure.append(caption,b);grid.append(figure);
  }
  article.append(head,grid,sourceLine(p));$('wall').append(article);
 }
 if(!subset.length)$('wall').append(node('div','这个场景暂时没有照片','empty'));
 pager($('topPager'));pager($('bottomPager'));
}
function fillCredit(target,p,full=false){
 target.replaceChildren();target.append(node('p',p.source.title||p.title,'credit-title'),node('p',`${p.source.artist||'作者见来源页'}${p.source.platform?' · '+p.source.platform:''}`));
 const row=node('p');if(p.source.page_url)row.append(link('照片来源页 ↗',p.source.page_url));if(p.source.license_url){row.append(document.createTextNode(' · '),link(p.source.license||'许可',p.source.license_url))}else if(p.source.license)row.append(document.createTextNode(' · '+p.source.license));target.append(row);
 if(full&&p.source.attribution)target.append(node('p',p.source.attribution));
 if(full&&p.source.uncertainty)target.append(node('p',p.source.uncertainty,'muted'));
 if(p.low_resolution_reference)target.append(node('p',`低分辨率色彩参考：本地输入只有 ${p.size.join(' × ')} px。全图与局部均来自这个已下载的预览，不能用于判断高像素原图的细节。`,'muted'));
 if(full)target.append(node('p','底图类型：'+p.base_label,'muted'));
 if(full)target.append(node('p','源文件 SHA-256：'+p.source_sha256,'mono'));
}
function renderCredits(){const pool=filtered();$('creditCount').textContent=`· ${pool.length} 张`;$('allCredits').replaceChildren();for(const p of pool){const c=node('div',null,'source-credit');fillCredit(c,p);$('allCredits').append(c)}}
function focusPanel(side,p,route){
 const image=$(side+'Image'),frame=$(side+'Frame'),crop=state.view==='crop';$(side+'Route').value=route;
 $(side+'Route').querySelector('option[value="original"]').textContent=p.base_label;
 frame.classList.toggle('crop',crop);image.src=p.outputs[route][crop?'crop_path':'preview_path'];image.alt=`${p.category_label} ${p.id} · ${routeLabel(p,route)} · ${crop?'原生局部':'全图'}`;
 image.style.width=crop?(p.roi_box[2]-p.roi_box[0])+'px':'';image.style.height=crop?(p.roi_box[3]-p.roi_box[1])+'px':'';
 $(side+'Native').href=p.outputs[route].native_path;$(side+'Native').textContent=p.low_resolution_reference?'打开当前尺寸 PNG ↗':'打开原尺寸 PNG ↗';$(side+'Size').textContent=p.size.join(' × ')+' px';
}
function renderFocus(){
 const p=photoById.get(state.photo),pool=filtered(),i=pool.findIndex(x=>x.id===p.id);$('focusTitle').textContent=p.category_label+' · '+shortTitle(p);$('focusTitle').title=p.title;
 $('focusSubtitle').textContent=`${p.id} · 输入照片 ${p.size.join(' × ')} px${p.batch_label?' · '+p.batch_label:''}${p.low_resolution_reference?' · 低分辨率色彩参考':''}`;$('focusPosition').textContent=`${i+1} / ${pool.length}`;
 $('previousPhoto').disabled=i<=0;$('nextPhoto').disabled=i>=pool.length-1;focusPanel('left',p,state.left);focusPanel('right',p,state.right);
 const w=p.roi_box[2]-p.roi_box[0],h=p.roi_box[3]-p.roi_box[1];
 $('viewHint').textContent=(state.view==='crop'?`同一输入照片坐标的 ${w} × ${h} px 局部，以原生像素显示；窗口较窄时可横向滚动。仅裁剪，不额外锐化。`:'全图使用预生成的统一预览（长边不超过 1280 px）；查看细节请切换原生局部，已下载的完整尺寸请打开 PNG。')+(p.low_resolution_reference?' 此照片的输入本身是低分辨率预览，仅适合看颜色；这里的原生局部不代表高像素原图细节。':'');
 $('thumbs').replaceChildren();for(const route of routes){const b=node('button',null,'thumb'),img=document.createElement('img');b.type='button';b.setAttribute('aria-pressed',String(state.right===route));b.setAttribute('aria-label','将 '+routeLabel(p,route)+' 放到右侧');img.src=p.outputs[route].preview_path;img.alt='';img.loading='lazy';img.decoding='async';b.append(img,node('span',routeLabel(p,route)));b.onclick=()=>commit({right:route});$('thumbs').append(b)}
 const review=D.reviews[p.id],second=D.second_reviews[p.id],hasRoot=Boolean(review?.notes),hasSecond=Boolean(second?.notes);$('reviewSection').classList.toggle('hidden',!hasRoot&&!hasSecond);$('rootReview').classList.toggle('hidden',!hasRoot);$('secondReview').classList.toggle('hidden',!hasSecond);$('reviewNotes').textContent=review?.notes||'';$('secondReviewNotes').textContent=second?.notes||'';
 $('reviewPreference').textContent=review?.preferred_routes?.length?'记录中的偏好：'+review.preferred_routes.map(r=>names[r]).join(' / '):'';
 fillCredit($('photoCredit'),p,true);
}
function navigatePhoto(delta){const pool=filtered(),i=pool.findIndex(p=>p.id===state.photo),next=Math.min(pool.length-1,Math.max(0,i+delta));if(next!==i)commit({photo:pool[next].id,page:Math.floor(next/state.per)+1},true)}
function render(){
 document.querySelector('.fields').classList.toggle('hidden',state.mode==='focus');
 $('scene').value=state.scene;$('oldRoute').value=state.old;$('newRoute').value=state.new;$('perPage').value=String(state.per);$('view').value=state.view;
 const focus=state.mode==='focus';$('wallView').classList.toggle('hidden',focus);$('focusView').classList.toggle('hidden',!focus);$('topPager').classList.toggle('hidden',focus);
 $('wallMode').setAttribute('aria-pressed',String(!focus));$('focusMode').setAttribute('aria-pressed',String(focus));
 if(focus)renderFocus();else renderWall();renderCredits();
}
function init(){
 $('photoCount').textContent=D.photo_count;$('outputCount').textContent=D.native_output_count;$('routeCount').textContent=D.route_count;$('thumbCount').textContent=D.route_count;
 $('sourceKindNote').textContent=D.raw_baseline_count===D.photo_count?'全部来自真实 RAW，按同一参数基础显影；没有套用专家修图，也没有人为压暗或加偏色。基础显影含必要的白平衡与色彩转换。':'请检查本页 RAW 来源标记。';
 $('resolutionNote').textContent=D.low_resolution_reference_count?`其中 ${D.low_resolution_reference_count} 张为低分辨率色彩参考，已逐张标注。`:'所有尺寸以本地实际输入照片为准。';
 option($('scene'),'all','全部场景');for(const c of D.categories)option($('scene'),c.id,c.label);
 for(const route of oldRoutes)option($('oldRoute'),route,names[route]);for(const route of newRoutes)option($('newRoute'),route,names[route]);
 for(const route of routes){option($('leftRoute'),route,names[route]);option($('rightRoute'),route,names[route])}
 $('scene').onchange=()=>commit({scene:$('scene').value,page:1});$('perPage').onchange=()=>commit({per:Number($('perPage').value),page:1});
 $('oldRoute').onchange=()=>{const r=$('oldRoute').value;commit({old:r,...(state.left.startsWith('old_')?{left:r}:{})})};$('newRoute').onchange=()=>setNew($('newRoute').value);
 $('wallMode').onclick=$('backToWall').onclick=()=>commit({mode:'wall'},true);$('focusMode').onclick=()=>commit({mode:'focus'},true);
 $('leftRoute').onchange=()=>commit({left:$('leftRoute').value});$('rightRoute').onchange=()=>commit({right:$('rightRoute').value});$('view').onchange=()=>commit({view:$('view').value});
 $('originalPair').onclick=()=>commit({left:'original',right:state.new});$('stylePair').onclick=()=>commit({left:state.old,right:state.new});$('swap').onclick=()=>commit({left:state.right,right:state.left});
 $('previousPhoto').onclick=()=>navigatePhoto(-1);$('nextPhoto').onclick=()=>navigatePhoto(1);
 const facts=["24 张真实 RAW，每张 12 个版本，共 288 份原尺寸 PNG；其中 192 个对照复用第一轮，新增 96 个场景版本。", "四个新增版本共享同一源图分析和同一明暗底图，再分别应用 Portra40070、Fuji400H70 或现有青橙70。基础显影、风格资产和明暗曲线均未改变。", "第一轮自动明暗仅看源图分布；场景版额外使用原图的两个视图识别光照。识别分数不是概率，也不能证明真实拍摄意图。", "中间列可选择现有风格或第一轮自动版本，右列可选择场景版、第一轮自动或只换色对照。所有版本名称明确标示，便于检查真正有效的部分。", "风格剂量固定70%，技术曲线有边界；不做白平衡修复、主体分区补光、锐化或生成细节。严重欠曝和强黄光仍需后续处理。", "所有图片都是预先保存的本地结果，切换不会重新推理或调整像素。全图长边不超过1280px，原生同坐标局部为512px，完整尺寸从PNG链接查看。", "这仍是已见开发集，未读取保留测试图片；助理看图判断不是独立用户偏好验收，尚未改变生产默认。"];
 for(const fact of facts)$('facts').append(node('li',fact));
 const author=node('p',`LUT 署名：${D.lut_author||'见上游仓库'}。`),license=node('p');if(D.lut_license_url)license.append(link(D.lut_license||'许可',D.lut_license_url));else license.textContent=D.lut_license;
 license.append(document.createTextNode(' · '));if(D.lut_repository)license.append(link('上游 LUT 仓库',D.lut_repository));$('lutCredit').append(author,license,node('p','固定提交：'+D.lut_commit,'mono'),node('p','胶片名称表示配方所近似的风格，不代表商标方背书，也不保证准确重现真实胶片。','muted'));
 for(const item of D.provenance)$('provenance').append(link(item.label,item.url));
 for(const item of D.limitations)$('limitations').append(node('li',item));$('limitationsDetails').classList.toggle('hidden',!D.limitations.length);
 $('receiptHash').textContent='输出记录 SHA-256：'+D.receipt_sha256;
 readHash();saveHash();render();
}
window.addEventListener('hashchange',()=>{readHash();render()});
document.addEventListener('keydown',event=>{if(state.mode!=='focus'||['SELECT','INPUT','TEXTAREA','BUTTON'].includes(document.activeElement.tagName))return;if(event.key==='ArrowLeft'){event.preventDefault();navigatePhoto(-1)}else if(event.key==='ArrowRight'){event.preventDefault();navigatePhoto(1)}else if(event.key==='Escape')commit({mode:'wall'},true)});
init();
</script>
</body></html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE, help="Completed experiment directory")
    parser.add_argument("--output", type=Path, help="HTML destination; defaults to <root>/index.html")
    parser.add_argument("--expect-count", type=int, help="Require this many photographs")
    args = parser.parse_args()
    try:
        build(args.root, args.output, args.expect_count)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Gallery build failed: {error}\n")
