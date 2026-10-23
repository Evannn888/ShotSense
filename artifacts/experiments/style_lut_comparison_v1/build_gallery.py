"""Build a local, self-contained comparison UI from the completed run receipt.

This script only writes index.html. It neither renders nor changes image pixels.
Run after render_comparison.py has produced run_receipt.json. Optional assistant
inspection notes can be added later and this page regenerated independently.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import quote


HERE = Path(__file__).resolve().parent


ROUTE_NAMES = {
    "original": "原图 · Original",
    "old_warm_film_70": "现有暖胶片 · Warm Film · 70%",
    "old_clean_film_70": "现有清透胶片 · Clean Film · 70%",
    "old_teal_orange_70": "现有青橙电影 · Teal & Orange · 70%",
    "kodak_portra_160_70": "Kodak Portra 160 · 70%",
    "kodak_portra_160_100": "Kodak Portra 160 · 100%",
    "kodak_portra_400_70": "Kodak Portra 400 · 70%",
    "kodak_portra_400_100": "Kodak Portra 400 · 100%",
    "fuji_400h_70": "Fuji 400H · 70%",
    "fuji_400h_100": "Fuji 400H · 100%",
    "fuji_superia_reala_100_70": "Fuji Superia Reala 100 · 70%",
    "fuji_superia_reala_100_100": "Fuji Superia Reala 100 · 100%",
    "kodak_kodachrome_64_70": "Kodak Kodachrome 64 · 70%",
    "kodak_kodachrome_64_100": "Kodak Kodachrome 64 · 100%",
    "fuji_provia_100f_70": "Fuji Provia 100F · 70%",
    "fuji_provia_100f_100": "Fuji Provia 100F · 100%",
}

CATEGORIES = {
    "portrait_skin": "人像 / 肤色",
    "indoor_mixedlight": "室内 / 混合光",
    "backlight_highcontrast": "逆光 / 高反差",
    "landscape_flatlight": "风景 / 阴天",
    "sunset_warmintent": "夕照 / 暖色意图",
    "night_dimintent": "夜景 / 暗调意图",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def local_url(value):
    path = Path(value)
    resolved = (HERE / path).resolve()
    if path.is_absolute() or HERE not in resolved.parents or not resolved.is_file():
        raise ValueError("Missing or non-local gallery file: " + str(value))
    return quote(path.as_posix(), safe="/")


def build():
    receipt_path = HERE / "run_receipt.json"
    if not receipt_path.is_file():
        raise SystemExit("run_receipt.json is not ready; complete native rendering first.")
    receipt = read_json(receipt_path)
    candidates = read_json(HERE / "source_candidates.json")
    assets = read_json(HERE / "assets" / "manifest.json")
    photos = receipt["photos"]
    if receipt["photo_count"] != 12 or len(photos) != 12:
        raise ValueError("This frozen experiment must contain exactly 12 photographs")
    if receipt["native_output_count"] != 192:
        raise ValueError("This frozen experiment must contain exactly 192 native outputs")
    source_by_id = {row["id"]: row for row in candidates["photos"]}
    route_order = list(ROUTE_NAMES)
    display_photos = []
    for photo in photos:
        by_route = {row["route"]: row for row in photo["outputs"]}
        if len(photo["outputs"]) != 16 or set(by_route) != set(route_order):
            raise ValueError("Photo is missing a frozen route: " + photo["id"])
        output_rows = []
        for route in route_order:
            row = by_route[route]
            output_rows.append({
                "route": route,
                "native_path": local_url(row["native_path"]),
                "preview_path": local_url(row["preview_path"]),
                "crop_path": local_url(row["crop_path"]),
                "file_sha256": row["file_sha256"],
            })
        display_photos.append({
            "id": photo["id"],
            "category": photo["category"],
            "category_label": CATEGORIES.get(photo["category"], photo["category"]),
            "size": photo["size"],
            "roi_box": photo["roi_box"],
            "roi_reason": photo["roi_reason"],
            "source_sha256": photo["source_sha256"],
            "source": source_by_id[photo["id"]],
            "outputs": output_rows,
            "sheets": {
                name: {key: local_url(value) for key, value in sheet.items()}
                for name, sheet in photo["sheets"].items()
            },
        })
    review_path = HERE / "root_visual_review.json"
    reviews = read_json(review_path) if review_path.is_file() else None
    provenance_links = {
        "render_receipt": local_url("run_receipt.json"),
        "sources": local_url("source_candidates.json"),
        "lut_manifest": local_url("assets/manifest.json"),
        "protocol": local_url("PROTOCOL.zh-CN.md"),
        "freeze": local_url("freeze.json"),
    }
    if review_path.is_file():
        provenance_links["review"] = local_url("root_visual_review.json")
    payload = {
        "photos": display_photos,
        "route_order": route_order,
        "route_names": ROUTE_NAMES,
        "photo_count": receipt["photo_count"],
        "native_output_count": receipt["native_output_count"],
        "receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
        "all_frozen_files_unchanged": receipt["all_frozen_files_unchanged"],
        "lut_repository": assets["repository"],
        "lut_commit": assets["pinned_commit"],
        "lut_author": assets["author"],
        "lut_license": assets["license"],
        "lut_license_url": assets["license_url"],
        "reviews": reviews,
        "provenance_links": provenance_links,
    }
    # Source/review strings are data, never executable HTML or JavaScript.
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    output = HERE / "index.html"
    output.write_text(HTML.replace("__GALLERY_DATA__", encoded), encoding="utf-8")
    print("Gallery ready:", output)
    print("12 photos / 16 routes / 192 native PNGs; image files unchanged.")


HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>ShotSense · 现有风格与成熟 LUT 实图对照</title>
<style>
:root{font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans CJK SC","Microsoft YaHei",sans-serif;color:#202725;background:#f4f5f1;font-synthesis:none;line-height:1.55;--border:#dfe4db;--green:#315d48;--muted:#647066}
*{box-sizing:border-box}body{margin:0}button,select{font:inherit}button,select,a{touch-action:manipulation}a{color:var(--green);text-underline-offset:3px}button,select{border:1px solid #ccd5cb;background:#fff;border-radius:9px;color:#253a2d;min-height:42px}button{padding:7px 13px;cursor:pointer}button:hover{background:#eaf0e8}button:focus-visible,select:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #95bda7;outline-offset:3px}button:disabled{opacity:.4;cursor:default}select{padding:8px 34px 8px 10px;max-width:100%;width:100%}main{max-width:1540px;margin:auto;padding:32px 28px 48px}header{display:flex;justify-content:space-between;gap:24px;align-items:flex-start;margin-bottom:22px}h1{font-size:clamp(23px,3vw,34px);line-height:1.25;letter-spacing:-.03em;margin:7px 0 11px}h2{font-size:19px;margin:0 0 13px}p{margin:7px 0}.eyebrow{color:var(--green);letter-spacing:.12em;font-size:12px;font-weight:750}.sub{color:var(--muted);font-size:14px}.badge{padding:5px 10px;border-radius:20px;background:#e5ece1;white-space:nowrap;font-size:12px;display:inline-block}.counts{display:flex;gap:22px;white-space:nowrap;padding-top:6px}.counts strong{font-size:29px;display:block;line-height:1.15}.counts span{font-size:12px;color:var(--muted)}.notice{font-size:13px;border-left:3px solid #adbfa7;padding:10px 14px;background:#edf1e9;color:#47554a;margin:16px 0 22px}.controls{display:grid;grid-template-columns:auto minmax(220px,1fr) auto minmax(215px,.65fr);gap:12px;align-items:end;margin:20px 0}.field{display:block;font-size:12px;font-weight:650;color:#56665b}.field select{display:block;margin-top:5px;font-weight:400;font-size:14px}.nav{display:flex;gap:7px}.context{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;color:var(--muted);font-size:13px;margin:12px 0}.comparison{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:18px}.panel{background:#fff;border:1px solid var(--border);border-radius:15px;overflow:hidden;min-width:0}.panel-top{padding:14px 16px}.panel-label{font-size:11px;letter-spacing:.06em;color:var(--muted);margin-bottom:5px}.stage{background:#e8e9e4;height:min(65vh,700px);min-height:340px;display:flex;align-items:center;justify-content:center;overflow:auto;padding:14px}.stage img{display:block;width:100%;height:100%;object-fit:contain;image-rendering:auto}.stage.crop{height:544px;min-height:544px;justify-content:flex-start}.stage.crop img{width:512px;height:512px;min-width:512px;max-width:none;max-height:none;margin:auto;object-fit:contain}.panel-bottom{display:flex;gap:10px;justify-content:space-between;align-items:center;padding:10px 16px;font-size:12px;flex-wrap:wrap}.view-hint{font-size:12px;color:var(--muted);margin-top:9px}.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.section{background:#fff;border:1px solid var(--border);border-radius:14px;padding:20px;margin-top:20px}.review{background:#f9faf6}.review p{white-space:pre-wrap;font-size:14px}.review-preference{font-size:12px;color:var(--green);margin-top:12px}.sheet-links{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.sheet-item{background:#f3f5ef;padding:13px;border-radius:9px;font-size:13px}.sheet-item strong{display:block;font-size:14px;margin-bottom:5px}.sheet-item a{margin-right:13px;display:inline-block}summary{cursor:pointer;font-weight:650;font-size:16px}.thumbs{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px;margin-top:18px}.thumb{border:1px solid var(--border);border-radius:10px;overflow:hidden;background:#f2f3ee;min-width:0}.thumb button{padding:0;border:0;border-radius:0;background:transparent;width:100%;display:block;text-align:left;min-height:0;color:inherit}.thumb img{width:100%;height:190px;object-fit:contain;display:block;image-rendering:auto}.thumb .caption{padding:10px;background:#fff;min-height:65px;font-size:12px}.thumb.active{outline:2px solid #6b9478;outline-offset:1px}.caption strong{display:block;font-size:12px}.caption span{color:var(--muted);font-size:11px}.attribution{font-size:13px;color:#56625a;overflow-wrap:anywhere}.attribution p{margin:8px 0}.attribution .name{font-size:15px;color:#263a2d}.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:11px;overflow-wrap:anywhere}.provenance{display:flex;gap:16px;flex-wrap:wrap;margin-top:13px;font-size:12px}footer{font-size:12px;color:var(--muted);margin-top:20px}.hidden{display:none!important}
@media(max-width:1000px){main{padding:24px 18px}.controls{grid-template-columns:auto minmax(0,1fr) auto}.controls .view-field{grid-column:1/-1}.comparison{gap:12px}.stage{min-height:300px}.counts{gap:14px}.sheet-links{grid-template-columns:1fr}.thumbs{grid-template-columns:repeat(3,minmax(0,1fr))}.thumb img{height:165px}}
@media(max-width:650px){main{padding:22px 12px}header{display:block}.counts{margin-top:18px}.controls{grid-template-columns:auto minmax(0,1fr)}.swap{grid-column:1/-1}.comparison{grid-template-columns:1fr}.stage{height:58vh;min-height:300px}.thumbs{grid-template-columns:repeat(2,minmax(0,1fr))}.thumb img{height:155px}.section{padding:16px}.panel-top{padding:12px}.context{font-size:12px}}
</style>
</head>
<body><main>
<header><div><div class="eyebrow">SHOTSENSE / STYLE STUDY 01</div><h1>现有风格，与成熟 LUT 实图对照</h1><p class="sub">从肤色、灰白、暗部与高光出发，检查风格是否适合这张照片。</p><span class="badge">开发样本 · 开放标签检查</span></div><div class="counts"><div><strong id="photoCount">12</strong><span>张实图</span></div><div><strong>16</strong><span>条处理路线</span></div><div><strong id="outputCount">192</strong><span>份原尺寸 PNG</span></div></div></header>
<div class="notice">这 12 张均为此前使用过的开发照片；原始拍摄与上游调色历史不完全已知。助理检查时可见处理标签，属于主观筛选，尚未经过用户偏好验证，也不能证明未见照片上的优势。三组对照便于观察，并不代表现成 LUT 与当前配方有同样的审美目标。</div>
<div class="controls"><div class="nav"><button id="prev" aria-label="上一张照片">←</button><button id="next" aria-label="下一张照片">→</button></div><label class="field">选择照片<select id="photo"></select></label><button id="swap" class="swap">交换左右 ⇄</button><label class="field view-field">查看尺寸<select id="view"><option value="preview">全图预览 · 长边 ≤1280 px</option><option value="crop">原生局部 · 512 × 512 px</option></select></label></div>
<div class="context"><span id="photoMeta"></span><span id="position"></span></div>
<div class="comparison">
<section class="panel"><div class="panel-top"><div class="panel-label">LEFT / 左侧</div><label class="field">处理路线<select id="left"></select></label></div><div class="stage" id="leftStage"><img id="leftImage" alt="左侧处理结果"></div><div class="panel-bottom"><a id="leftNative" target="_blank" rel="noopener">打开原尺寸 PNG ↗</a><span id="leftType"></span></div></section>
<section class="panel"><div class="panel-top"><div class="panel-label">RIGHT / 右侧</div><label class="field">处理路线<select id="right"></select></label></div><div class="stage" id="rightStage"><img id="rightImage" alt="右侧处理结果"></div><div class="panel-bottom"><a id="rightNative" target="_blank" rel="noopener">打开原尺寸 PNG ↗</a><span id="rightType"></span></div></section>
</div>
<p class="view-hint" id="viewHint"></p>
<section class="section review" aria-labelledby="reviewHeading"><h2 id="reviewHeading">这张照片的检查记录</h2><div id="reviewNotes"></div><div id="reviewPreferred" class="review-preference"></div><p class="sub">检查者：本任务助理；开放标签主观检查，不是用户评审或盲测得分。</p></section>
<section class="section"><h2>整组看效果</h2><div class="sheet-links" id="sheets"></div><p class="sub">每组均包含原图、当前风格 70%、两款 LUT 的 70% 与 100%，排版顺序固定。</p></section>
<details class="section" open><summary>查看此照片的全部 16 条路线 <span class="sub">· 点击缩略图放到右侧</span></summary><div class="thumbs" id="thumbs"></div></details>
<section class="section attribution"><h2>照片来源与授权</h2><div id="source"></div><h2 style="margin-top:24px">LUT 来源与复现记录</h2><div id="lutAttribution"></div><div class="provenance" id="provenance"></div></section>
<footer>本页完全使用本地图片与脚本。全图预览采用统一缩放；局部来自同一原尺寸坐标，无额外锐化。页面显示与浏览器缩放、显示器色彩管理有关，最终核对请打开原尺寸 PNG。</footer>
</main>
<script id="gallery-data" type="application/json">__GALLERY_DATA__</script>
<script>
"use strict";
const data=JSON.parse(document.getElementById("gallery-data").textContent);
const $=id=>document.getElementById(id);
const labels=data.route_names;
const state=new URLSearchParams(location.hash.slice(1));
function option(value,text){const node=document.createElement("option");node.value=value;node.textContent=text;return node;}
function appendText(parent,tag,text,className){const node=document.createElement(tag);node.textContent=text;if(className)node.className=className;parent.append(node);return node;}
function link(parent,text,url){if(!url)return;let parsed;try{parsed=new URL(url,location.href);}catch(_){return;}if(!["http:","https:","file:"].includes(parsed.protocol))return;const node=document.createElement("a");node.href=url;node.textContent=text;node.target="_blank";node.rel="noopener noreferrer";parent.append(node);return node;}
function routeKind(route){return route==="original"?"原图 / 已解码 sRGB":route.startsWith("old_")?"当前配方 · 技术调整 0%":"现成 Hald LUT · 技术调整 0%";}
data.photos.forEach((p,i)=>$("photo").append(option(p.id,String(i+1).padStart(2,"0")+" / "+p.category_label+" · "+p.id)));
for(const side of ["left","right"])data.route_order.forEach(route=>$(side).append(option(route,labels[route])));
$("photo").value=data.photos.some(p=>p.id===state.get("photo"))?state.get("photo"):data.photos[0].id;
$("left").value=data.route_order.includes(state.get("left"))?state.get("left"):"old_warm_film_70";
$("right").value=data.route_order.includes(state.get("right"))?state.get("right"):"kodak_portra_160_70";
$("view").value=state.get("view")==="crop"?"crop":"preview";
$("photoCount").textContent=data.photo_count;$("outputCount").textContent=data.native_output_count;
function currentPhoto(){return data.photos.find(p=>p.id===$("photo").value);}
function notesText(value){if(typeof value==="string")return value;if(Array.isArray(value))return value.map(notesText).filter(Boolean).join("\n");if(value&&typeof value==="object")return Object.entries(value).map(([key,item])=>key+"："+notesText(item)).join("\n");return value==null?"":String(value);}
function reviewsFor(id){if(!data.reviews)return null;const rows=Array.isArray(data.reviews)?data.reviews:(data.reviews.records||data.reviews.photos||[]);return rows.find(row=>(row.id||row.photo_id)===id)||null;}
function updateSide(side,photo){const route=$(side).value;const output=photo.outputs.find(row=>row.route===route);const crop=$("view").value==="crop";$(side+"Stage").classList.toggle("crop",crop);$(side+"Image").src=crop?output.crop_path:output.preview_path;$(side+"Image").alt=photo.id+" · "+labels[route]+(crop?" · 同坐标原生局部":" · 全图预览");$(side+"Native").href=output.native_path;$(side+"Native").title="SHA256: "+output.file_sha256;$(side+"Type").textContent=routeKind(route);}
function updateAttribution(photo){const source=photo.source;const box=$("source");box.replaceChildren();appendText(box,"p",source.title||photo.id,"name");const author=appendText(box,"p","作者："+(source.artist||"来源未提供")+" · "+(source.source_platform||""));const license=appendText(box,"p","授权：");link(license,source.license||"参见原始页面",source.license_url);const page=appendText(box,"p","");link(page,"打开照片原始发布页 ↗",source.page_url);appendText(box,"p","来源说明："+(source.source_variant||"见来源清单"));appendText(box,"p","本次输出是对来源照片的风格变换；上游调色历史未知，原图不等于未经处理的 RAW。");appendText(box,"p","源文件 SHA256："+photo.source_sha256,"mono");}
function updateNotes(photo){const row=reviewsFor(photo.id);$("reviewNotes").replaceChildren();appendText($("reviewNotes"),"p",row?notesText(row.notes||row.observations||row):"图像已生成，助理的逐图检查记录尚未补入本页。");const preferred=row&&(row.preferred_routes||row.preferred);$("reviewPreferred").textContent=preferred?"助理偏好候选（待用户判断）："+(Array.isArray(preferred)?preferred.map(r=>labels[r]||r).join("；"):notesText(preferred)):"";}
function updateSheets(photo){const box=$("sheets");box.replaceChildren();for(const [name,label]of [["warm","暖胶片 / Warm"],["clean","清透胶片 / Clean"],["cinema","电影与街景 / Cinema"]]){if(!photo.sheets[name])continue;const item=document.createElement("div");item.className="sheet-item";appendText(item,"strong",label);link(item,"全图六宫格 ↗",photo.sheets[name].overview);link(item,"512px 局部六宫格 ↗",photo.sheets[name].detail);box.append(item);}}
function updateThumbs(photo){const box=$("thumbs");box.replaceChildren();photo.outputs.forEach(output=>{const card=document.createElement("article");card.className="thumb"+(output.route===$("right").value?" active":"");const button=document.createElement("button");button.type="button";button.title="在右侧查看 "+labels[output.route];const image=document.createElement("img");image.src=output.preview_path;image.alt=photo.id+" · "+labels[output.route];image.loading="lazy";button.append(image);const caption=document.createElement("div");caption.className="caption";appendText(caption,"strong",labels[output.route]);appendText(caption,"span",routeKind(output.route));button.append(caption);button.addEventListener("click",()=>{$("right").value=output.route;render(false);});card.append(button);box.append(card);});}
let lastPhoto=null;
function render(rebuild=true){const photo=currentPhoto(),index=data.photos.indexOf(photo),crop=$("view").value==="crop";updateSide("left",photo);updateSide("right",photo);$("photoMeta").textContent=photo.category_label+" · "+photo.size[0]+" × "+photo.size[1]+" px";$("position").textContent=String(index+1).padStart(2,"0")+" / "+data.photo_count+" · "+photo.id;$("prev").disabled=index===0;$("next").disabled=index===data.photos.length-1;$("viewHint").textContent=crop?"同坐标局部，裁切范围 ["+photo.roi_box.join(", ")+"]，关注："+photo.roi_reason+"。512 px 按 CSS 原生尺寸显示；小屏可在面板内横向滚动。":"全图以相同边界框完整显示，预览长边不超过 1280 px；JPEG 预览用于快速比较，原尺寸 PNG 保留完整像素。";if(rebuild||lastPhoto!==photo.id){updateNotes(photo);updateAttribution(photo);updateSheets(photo);updateThumbs(photo);lastPhoto=photo.id;}else{Array.from($("thumbs").children).forEach((node,i)=>node.classList.toggle("active",photo.outputs[i].route===$("right").value));}const query=new URLSearchParams({photo:photo.id,left:$("left").value,right:$("right").value,view:$("view").value});try{history.replaceState(null,"","#"+query.toString());}catch(_){/* file: browser may restrict history */}}
$("photo").addEventListener("change",()=>render());for(const id of ["left","right","view"])$(id).addEventListener("change",()=>render(false));$("swap").addEventListener("click",()=>{const old=$("left").value;$("left").value=$("right").value;$("right").value=old;render(false);});function move(delta){const index=data.photos.indexOf(currentPhoto());const next=Math.max(0,Math.min(data.photos.length-1,index+delta));$("photo").value=data.photos[next].id;render();}$("prev").addEventListener("click",()=>move(-1));$("next").addEventListener("click",()=>move(1));
const attribution=$("lutAttribution");appendText(attribution,"p","六款 LUT 作者：Pat David；来源集合：NatronGitHub/clut；授权："+data.lut_license+"。原始 LUT 文件未修改；照片输出为应用 LUT 后的变换结果。");const lutLinks=appendText(attribution,"p","");link(lutLinks,"查看上游集合 ↗",data.lut_repository);lutLinks.append(document.createTextNode(" · "));link(lutLinks,"查看 LUT 授权 ↗",data.lut_license_url);appendText(attribution,"p","固定提交："+data.lut_commit,"mono");appendText(attribution,"p","处理条件：统一已解码 RGB 输入；现有三风格各 70%，六款现成 LUT 各 70% / 100%；技术调整均为 0%。LUT 以 16 位表格精度采样，按编码 sRGB 域直接应用，不加肤色适配或黑白端点恢复。");appendText(attribution,"p","完成记录 SHA256："+data.receipt_sha256,"mono");appendText(attribution,"p",data.all_frozen_files_unchanged?"完成记录确认：冻结源文件保持一致；原尺寸 PNG 已逐像素回读校验。":"请检查运行记录中的冻结文件状态。");const fileNames={render_receipt:"生成记录 JSON",sources:"照片来源清单",lut_manifest:"LUT 资产及授权清单",protocol:"实验协议",freeze:"冻结文件清单",review:"助理检查记录 JSON"};for(const [name,url]of Object.entries(data.provenance_links))link($("provenance"),fileNames[name]||name,url);
render();
</script></body></html>
'''


if __name__ == "__main__":
    build()
