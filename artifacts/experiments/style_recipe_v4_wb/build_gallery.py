"""Display saved native WB comparison results. This page never edits photo pixels."""
from pathlib import Path
import json
import hashlib

HERE=Path(__file__).resolve().parent
REASONS={
    'consistent_bounded_neutral_correction':'已执行颜色调整，效果见实图',
    'near_gray_source':'近灰输入，保持原图',
    'recognition_unavailable':'缺少场景证据，保持原图',
    'document_preserved':'文字／图形保护，保持原图',
    'very_dark_source':'过暗，保持原图',
    'two_view_dark_night_retained':'保留夜色，保持原图',
    'unsupported_color_mapping':'颜色映射不可靠，保持原图',
    'insufficient_neutral_candidates':'缺少中性色证据，保持原图',
    'no_supported_neutral_improvement':'候选未改善中性色证据，保持原图',
    'spatial_neutral_disagreement':'不同区域纠偏方向不一致，保持原图',
    'white_balance_unavailable_or_rejected':'纠偏未通过检查，保持原图',
    'candidate_fallback':'流程回退，保持原图',
}

def read(path):
    return json.loads(path.read_text())

def local(path):
    p=Path(path)
    if p.is_absolute() or '..' in p.parts or ':' in str(p) or not (HERE/p).is_file():
        raise ValueError('Invalid or missing local file: '+str(path))
    return p.as_posix()

def build():
    receipt=read(HERE/'run_receipt.json');sources=read(HERE/'source_candidates.json')
    rows=receipt['photos'];by_source={p['id']:p for p in sources['photos']}
    assert len(rows)==8 and receipt['photo_count']==8 and receipt['native_output_count']==16
    photos=[]
    for p in rows:
        source=by_source[p['id']];outputs={r['route']:r for r in p['outputs']}
        if set(outputs)!={'original','wb_only'}:raise ValueError('Expected exact original/WB-only routes')
        assert p['source_sha256']==source['sha256']
        wb=p.get('wb_metadata',p.get('wrapper_metadata',{}).get('white_balance',{}))
        if not wb:raise ValueError('Missing WB metadata: '+p['id'])
        reason=wb.get('reason','unknown');applied=bool(wb.get('applied'))
        state='已执行颜色调整' if applied else '保持原图'
        artist=source.get('artist') or '本地信息未确定摄影者'
        if artist.startswith('Individual source photographer not identified'):artist='本地信息未确定摄影者'
        paths={route:{k:local(row[k]) for k in ('native_path','preview_path','crop_path')}
               for route,row in outputs.items()}
        photos.append({'id':p['id'],'title':source.get('subject_zh',p['id']),
            'size':p['size'],'roi':p['roi_box'],'roi_reason':p.get('roi_reason',''),
            'source_sha256':p['source_sha256'],'outputs':paths,'wb':wb,
            'state':state,'reason':REASONS.get(reason,reason),
            'notes':'','second_notes':'','artist':artist})
    for filename,field in [('root_visual_review.json','notes'),('independent_visual_review.json','second_notes')]:
        if not (HERE/filename).exists():continue
        review=read(HERE/filename)
        for row in review.get('records',review.get('photos',review.get('reviews',[]))):
            for p in photos:
                if p['id']==row.get('id'):
                    p[field]=row.get('notes') or row.get('conclusion') or row.get('note_zh') or ''
    links=[]
    for name,label in [('REPORT.zh-CN.md','本轮结论'),('NEXT_STEP.zh-CN.md','后续设计决定'),('PROTOCOL.md','固定对照方法'),
        ('source_only_visual_review.json','输出前的源图观察'),('run_receipt.json','完整运行记录'),
        ('source_candidates.json','8张源图与训练来源'),('freeze.json','推理前固定记录'),
        ('independent_native_audit.json','独立数值检查'),('root_visual_review.json','主助理实图检查'),
        ('independent_visual_review.json','第二助理实图检查')]:
        if (HERE/name).exists():links.append({'url':local(name),'label':label})
    for p in (HERE/'licenses').glob('*'):
        if p.is_file():links.append({'url':local(p.relative_to(HERE)),'label':p.name})
    assert receipt['wb_applied_count']==1 and receipt['pure_color_identity_count']==7
    data={'photos':photos,'links':links,'receipt_sha256':hashlib.sha256((HERE/'run_receipt.json').read_bytes()).hexdigest()}
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    html=TEMPLATE.replace('__PAYLOAD__',payload)
    (HERE/'index.html').write_text(html)
    print('WB gallery ready: 8 sources / 2 routes / 16 native PNG; saved pixels unchanged')

TEMPLATE=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ShotSense · 先看偏色是否真的改善</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f3f1;color:#252525;font:14px/1.6 system-ui,-apple-system,"Noto Sans CJK SC",sans-serif}main{max-width:1500px;margin:auto;padding:28px}h1{font-size:30px;line-height:1.25;margin:9px 0 14px}h2{font-size:17px;margin:0}p{margin:8px 0}.muted{color:#666}.eyebrow{letter-spacing:.16em;font-size:11px;font-weight:650}.counts{display:flex;gap:26px;margin:20px 0}.counts strong{font-size:27px}.counts span{color:#666;margin-left:7px}.controls{background:white;border:1px solid #ddd;border-radius:9px;padding:14px;margin:20px 0;display:flex;gap:15px;align-items:center;flex-wrap:wrap}button,select{padding:9px 12px;border:1px solid #ccc;border-radius:6px;background:white;color:inherit;font:inherit;cursor:pointer}button[aria-pressed=true]{background:#292929;color:white}.photo{margin:22px 0;border:1px solid #d8d8d8;border-radius:10px;overflow:hidden;background:white}.head{padding:13px 17px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}.head small{color:#777}.status{font-size:12px;background:#efefea;padding:5px 10px;border-radius:5px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:#ddd}.panel{background:white;min-width:0}.label{padding:9px 15px;font-size:13px}.frame{height:420px;padding:9px;display:flex;justify-content:center;align-items:center;background:#e9e9e9;overflow:auto}.frame img{height:100%;width:100%;object-fit:contain}.frame.crop{height:538px;justify-content:flex-start}.frame.crop img{width:512px;height:512px;max-width:none;flex-shrink:0;margin:auto}.native{padding:9px 15px;font-size:12px;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}a{color:#444}.notes{padding:12px 17px;font-size:13px;border-top:1px solid #e6e6e6}.notes p{white-space:pre-wrap}.meta{padding:10px 17px;font-size:12px;color:#555}.links{display:flex;gap:15px;flex-wrap:wrap;font-size:12px;margin:14px 0}.hidden{display:none!important}details{padding:15px;background:white;border:1px solid #ddd;border-radius:8px;margin:22px 0}summary{cursor:pointer;font-weight:600}.mono{font-family:monospace;overflow-wrap:anywhere;font-size:11px}.footer{font-size:12px;color:#777}.empty{padding:50px;text-align:center}
@media(max-width:760px){main{padding:18px 10px}h1{font-size:24px}.pair{grid-template-columns:1fr}.frame{height:390px}.counts{gap:14px}.counts strong{font-size:22px}.head{padding:11px}.label{padding:8px 11px}}
</style><main>
<div class="eyebrow">SHOTSENSE / WHITE BALANCE ONLY</div><h1>先看偏色是否真的改善</h1>
<p>同一张 RAW 的固定基础显影，对照当前白平衡结果。这一轮不加提亮和风格，避免把更亮或更浓误当成纠偏。</p>
<p class="muted">8 张来自前轮的开发底图，包含普通室内、混合光、人像、白花，以及烛光、夕照、冷雾和夜景。没有专家修图输入，也没有人为加偏色。</p>
<p class="muted">“保持原图”是实际处理结果：可能是在保护气氛，也可能仍没解决偏色。两种情况需分别看图判断。</p>
<p><strong>本轮结论：暂不接入自动流程。</strong>7 张像素完全未变，黄色室内和混合光仍未改善；唯一变化的冷雾照片变暖，削弱了原有蓝调。下面保留全部实际结果供对照。</p>
<div class="counts"><div><strong>8</strong><span>张 RAW 底图</span></div><div><strong>2</strong><span>种版本</span></div><div><strong>16</strong><span>份原尺寸 PNG</span></div></div>
<div class="controls"><label>查看照片 <select id="photo"><option value="all">全部 8 张</option></select></label><button id="preview" aria-pressed="true">全图对照</button><button id="crop" aria-pressed="false">原生 512 局部</button></div>
<p id="status" class="muted"></p><div id="wall"></div>
<details><summary>本轮方法、来源与完整记录</summary><p>所有图片都是本地保存的实际输出，页面切换不重新调色。全图预览长边不超过1280px，裁切取同一输入坐标512px，以原生像素显示。原尺寸PNG链接保留全部实际尺寸。</p><p>当前模块是受限制的显示sRGB颜色纠偏，并不测得真实照明、Kelvin或皮肤分区。没有去噪、锐化、生成细节或修改RAW显影。场景相似度不等于拍摄意图。</p><p>全部为已见TRAIN开发照片，助理意见不是独立用户偏好验收；生产默认尚未切换。本页不上传照片、不实时运行模型。</p><div id="links" class="links"></div><p class="mono" id="receipt"></p></details>
<p class="footer">FiveK 仅限本地研究比较；逐图 Adobe／Adobe+MIT 对应尚未核实。白平衡模型原许可随记录提供。中性灰背景、等比显示，页面不额外锐化。</p>
</main><script>
const D=__PAYLOAD__;let view='preview',photo='all';
const $=id=>document.getElementById(id);
function node(tag,text,cls){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e}
function save(){location.replace('#photo='+encodeURIComponent(photo)+'&view='+view)}
function render(){
 $('wall').replaceChildren();const rows=D.photos.filter(p=>photo==='all'||p.id===photo);$('status').textContent=rows.length+' 张同图对照 · '+(view==='crop'?'同一坐标原生局部；局部不能代表整张照片':'基础显影 / 当前白平衡');
 $('preview').setAttribute('aria-pressed',String(view==='preview'));$('crop').setAttribute('aria-pressed',String(view==='crop'));
 for(const p of rows){const card=node('section',undefined,'photo');card.dataset.photo=p.id;const head=node('div',undefined,'head'),label=node('div');label.append(node('h2',p.title),node('small',p.id+' · '+p.size.join(' × ')+' px'));head.append(label,node('span',p.reason,'status'));card.append(head);const pair=node('div',undefined,'pair');
 for(const [route,name] of [['original','未修 RAW 的固定基础显影'],['wb_only','当前白平衡 · '+p.state]]){const panel=node('div',undefined,'panel');panel.append(node('div',name,'label'));const frame=node('div',undefined,'frame'+(view==='crop'?' crop':'')),img=document.createElement('img');img.src=p.outputs[route][view==='crop'?'crop_path':'preview_path'];img.alt=p.id+' · '+name;img.loading='lazy';frame.append(img);panel.append(frame);const foot=node('div',undefined,'native'),a=node('a','打开原尺寸 PNG ↗');a.href=p.outputs[route].native_path;a.target='_blank';a.rel='noopener';a.dataset.route=route;foot.append(a,node('span',p.size.join(' × ')+' px'));panel.append(foot);pair.append(panel)}
 card.append(pair);const meta=node('div',p.artist+' · '+(view==='crop'?'局部位置：'+p.roi.join(', ')+'；'+p.roi_reason:'仅白平衡，不含提亮或 LUT'),'meta');card.append(meta);
 if(p.notes||p.second_notes){const notes=node('div',undefined,'notes');if(p.notes)notes.append(node('strong','主助理实图意见'),node('p',p.notes));if(p.second_notes)notes.append(node('strong','第二助理实图意见'),node('p',p.second_notes));card.append(notes)}
 $('wall').append(card)}
}
for(const p of D.photos){const o=node('option',p.title+' · '+p.id);o.value=p.id;$('photo').append(o)}
const hash=new URLSearchParams(location.hash.slice(1));if(D.photos.some(p=>p.id===hash.get('photo')))photo=hash.get('photo');if(hash.get('view')==='crop')view='crop';$('photo').value=photo;
$('photo').onchange=()=>{photo=$('photo').value;save();render()};$('preview').onclick=()=>{view='preview';save();render()};$('crop').onclick=()=>{view='crop';save();render()};
for(const l of D.links){const a=node('a',l.label);a.href=l.url;a.target='_blank';a.rel='noopener';$('links').append(a)}$('receipt').textContent='运行记录 SHA-256：'+D.receipt_sha256;render();
</script></html>'''

if __name__=='__main__':build()
