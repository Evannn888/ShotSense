"""Make actual saved development-output review assets after frozen training."""
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_png(path, rgb):
    info = PngImagePlugin.PngInfo(); info.add(b'sRGB', b'\0')
    Image.fromarray(rgb).save(path, pnginfo=info)
    with Image.open(path) as image:
        if not np.array_equal(np.asarray(image), rgb): raise ValueError('Review PNG pixel mismatch')


def build():
    report = json.loads((HERE/'report.json').read_text())
    out = HERE/'review'; out.mkdir(exist_ok=False); (out/'previews').mkdir()
    rows = []; photos = json.loads((HERE/'source_manifest.json').read_text())['photos']
    source_rows = {p['source_id']: p for p in photos}
    receipts = json.loads((HERE/'prepared/receipt.json').read_text())
    by_id = {p['source_id']: p for p in receipts['records']}
    with np.load(HERE/'fit/seed42/validation_predictions.npz', allow_pickle=False) as f:
        ids, selections = f['ids'].tolist(), f['selected'].tolist()
    for index, (pid, selected, metric) in enumerate(zip(ids, selections, report['validation'])):
        if metric['id'] != pid: raise ValueError('Validation review ordering mismatch')
        rec = json.loads((HERE/'prepared'/by_id[pid]['path']).read_text())
        path = HERE/rec['array_path']
        if sha(path) != rec['array_sha256']: raise ValueError('Prepared output array changed')
        with np.load(path, allow_pickle=False) as cache:
            original, rule, model = cache['source'], cache['rule_baseline'], cache['actions'][selected]
        if not rec['guards'][selected]['legal']: raise ValueError('Review selection must be legal')
        files = {}
        for label, array in [('original', original), ('rule', rule), ('model', model)]:
            name = f'previews/{index:02}-{label}.png'; save_png(out/name, array); files[label] = name
        target = ROOT/source_rows[pid]['target_view_path']
        if sha(target) != source_rows[pid]['target_view_sha256']: raise ValueError('Reference view changed')
        target_name = f'previews/{index:02}-expert-reference.png'; shutil.copyfile(target, out/target_name)
        files['reference'] = target_name
        rows.append({'id': pid, 'index': index, 'action': rec['action_ids'][selected],
                     'action_index': selected, 'files': files, 'metrics': metric,
                     'size': rec['size'], 'attributes': rec['attributes'],
                     'identity': bool(selected == 0), 'guards': rec['guards'][selected]})
    payload = {'scope': report['scope'], 'proxyGatesPass': report['all_proxy_gates_pass'],
               'trainPhotos': report['train_photos'], 'validationPhotos': report['validation_photos'],
               'displaySeed': 42, 'checkpointSha256': report['seeds'][0]['checkpoint_sha256'],
               'reportSha256': sha(HERE/'report.json'), 'cases': rows}
    (out/'data.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n')
    (out/'index.html').write_text(HTML)
    (out/'style.css').write_text(CSS)
    (out/'app.js').write_text(JS)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
    labels = [('original', 'RAW BASE'), ('rule', 'FIXED RULE'), ('model', 'LEARNED SEED42'), ('reference', 'EXPERT C / REFERENCE')]
    for start in range(0, len(rows), 5):
        subset = rows[start:start+5]
        sheet = Image.new('RGB', (1280, len(subset)*260+40), '#171a18'); draw = ImageDraw.Draw(sheet)
        for c, (_, title) in enumerate(labels): draw.text((c*320+12, 10), title, fill='#ddcfad', font=font)
        for r, case in enumerate(subset):
            top = 40+r*260
            for c, (key, _) in enumerate(labels):
                with Image.open(out/case['files'][key]) as image:
                    image = image.convert('RGB'); image.thumbnail((310, 215), Image.Resampling.LANCZOS)
                    sheet.paste(image, (c*320+(320-image.width)//2, top+30+(215-image.height)//2))
                text = case['id'].split('-')[0] + (' / '+case['action'] if key == 'model' else '')
                draw.text((c*320+8, top+5), text[:39], fill='white', font=font)
        sheet.save(out/f'sheet-{start//5+1}.png')
    (out/'manifest.json').write_text(json.dumps({'files':{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()},'source_report_sha256':sha(HERE/'report.json'),'copied_reference_is_not_model_output':True,'native_resolution_acceptance':False},indent=2)+'\n')
    print('Saved review:',len(rows),'validation photos; actual <=960px development outputs')


HTML = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ShotSense · 模型开发对照</title><link rel="stylesheet" href="style.css"><script defer src="app.js"></script><header><a href="http://127.0.0.1:8773/">ShotSense</a><span>模型开发对照</span><b id="status">读取训练结果…</b></header><main><p class="eyebrow">SOURCE-CONDITIONED ACTION MODEL · SEED 42</p><h1>看模型选了什么，也看它选错的地方。</h1><p id="scope"></p><nav><button id="prev" aria-label="上一张">← 上一张</button><select id="cases" aria-label="选择开发验证照片"></select><button id="next" aria-label="下一张">下一张 →</button></nav><section class="gallery"><figure><figcaption>固定 RAW 基础显影</figcaption><img id="original" alt="固定RAW显影的源图"></figure><figure><figcaption>现有技术规则 · 无配色</figcaption><img id="rule" alt="现有技术自动规则结果"></figure><figure><figcaption>学习式选择 · <span id="action"></span></figcaption><img id="model" alt="种子42模型实际选择的保存结果"></figure></section><div class="info"><strong id="identity"></strong><span id="size"></span></div><p id="cost"></p><details><summary>查看监督参考（Expert C，不是本模型的输出）</summary><img id="reference" class="reference" alt="仅用于监督与评估的Expert C参考"></details><footer>只展示已完成训练的开发结果，未替换现有自动模型。照片最长边不超过960px；不是原尺寸导出或原生细节验收。低频目标接近度不等于自然画质与个人偏好。FiveK研究例图及第三方配色沿用项目已有来源与许可。</footer></main></html>'''
CSS = '''*{box-sizing:border-box}body{margin:0;background:#171a18;color:#e8e8e1;font:14px/1.7 system-ui,sans-serif}header{display:flex;align-items:center;gap:20px;border-bottom:1px solid #343830;padding:18px 28px}header a{font-size:24px;font-weight:650;color:#deca9f;text-decoration:none}header span{color:#a6ad9e}header b{margin-left:auto;font-size:12px;color:#d1ba85}main{max-width:1650px;margin:auto;padding:25px 28px}.eyebrow{font-size:10px;letter-spacing:.15em;color:#a7af9a}h1{font-size:25px;font-weight:450;margin:8px 0}#scope{color:#a8b0a0;font-size:12px}nav{display:flex;gap:12px;margin:24px 0}button,select{font:inherit;border:1px solid #4e5744;background:#242c20;color:#e5e9de;border-radius:5px;padding:8px 12px}button{cursor:pointer}button:disabled{opacity:.35}select{min-width:0;max-width:480px;flex:1}.gallery{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}figure{margin:0;background:#101310;border:1px solid #353d2e;border-radius:7px;overflow:hidden}figcaption{padding:10px 12px;font-size:12px;color:#c3ceaf;min-height:46px}.gallery img{width:100%;height:45vh;max-height:600px;object-fit:contain;display:block}.info{display:flex;justify-content:space-between;gap:15px;margin-top:18px;color:#d5c399}.info span,#cost{font-size:11px;color:#a9b39a}details{margin-top:22px;border:1px solid #3d4634;border-radius:6px;padding:14px}summary{cursor:pointer;color:#bac7a6}.reference{display:block;max-width:100%;max-height:70vh;margin:15px auto}footer{margin-top:28px;border-top:1px solid #343c2d;padding-top:17px;color:#919e80;font-size:11px}button:focus-visible,select:focus-visible,summary:focus-visible,a:focus-visible{outline:2px solid #e0c58c;outline-offset:4px}@media(max-width:800px){header{padding:14px;flex-wrap:wrap;gap:8px 15px}header b{margin-left:0;width:100%}main{padding:20px 14px}h1{font-size:21px}.gallery{grid-template-columns:1fr}.gallery img{height:50vh}nav{gap:6px}button,select{font-size:11px;padding:8px}.info{flex-direction:column;gap:3px}}'''
JS = ''''use strict';let data,index=0;const $=id=>document.getElementById(id);const labels={original:'保留原片',technical_balanced:'温和明暗',balanced_portra400_70:'温和 + Portra',balanced_fuji400h_70:'温和 + Fuji',balanced_teal_70:'温和 + 青橙',strong_manual:'加强明暗',strong_portra400_70:'加强 + Portra',strong_fuji400h_70:'加强 + Fuji',strong_teal_70:'加强 + 青橙'};function render(){const c=data.cases[index];for(const k of ['original','rule','model','reference'])$(k).src=c.files[k];$('cases').value=String(index);$('action').textContent=labels[c.action]||c.action;$('identity').textContent=c.identity?'这张选择保留原片；没有用另一张结果替代。':'模型选择：'+(labels[c.action]||c.action);$('size').textContent=c.size.join(' × ')+' · 开发预览';$('cost').textContent='低频参考误差（越低越接近Expert C；不是画质评分）：原片 '+c.metrics.original_cost.toFixed(4)+' / 规则 '+c.metrics.fixed_rule_cost.toFixed(4)+' / 模型 '+c.metrics.seed_costs[0].toFixed(4);$('prev').disabled=index===0;$('next').disabled=index===data.cases.length-1;history.replaceState(null,'','#photo='+encodeURIComponent(c.id));}fetch('data.json').then(r=>{if(!r.ok)throw new Error('清单读取失败');return r.json()}).then(d=>{data=d;$('status').textContent=d.proxyGatesPass?'数值门槛通过 · 仍需画质验收':'候选未通过数值门槛 · 保留现有方案';$('scope').textContent=d.trainPhotos+'张训练 / '+d.validationPhotos+'张已见开发验证 · 只用源图特征选已有配方 · 监督参考不进入模型输入';d.cases.forEach((c,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=(i+1)+' / '+d.cases.length+' · '+c.id;$('cases').append(o)});const id=new URLSearchParams(location.hash.slice(1)).get('photo');const found=d.cases.findIndex(c=>c.id===id);index=found<0?0:found;$('cases').addEventListener('change',e=>{index=Number(e.target.value);render()});$('prev').addEventListener('click',()=>{if(index>0){index--;render()}});$('next').addEventListener('click',()=>{if(index<data.cases.length-1){index++;render()}});render()}).catch(e=>{$('status').textContent='保存结果暂时无法读取';console.error(e)});'''


if __name__ == '__main__': build()
