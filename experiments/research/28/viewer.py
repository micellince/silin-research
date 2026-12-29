"""Build the standalone #28 inspector using only the Python standard library.

From this directory run python3 viewer.py after producing results/view.json.
No exported text is executed as markup. The browser never needs the source
JSON, a network connection, a local server, or a separate JS bundle.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

HTML = r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'; base-uri 'none'">
<title>Silin 28 · 认知快照与记忆召回</title>
<style>
:root {color-scheme:light;--bg:#f5f6f8;--card:white;--ink:#1d2737;--muted:#536478;--line:#dce2e8;--wash:#f5f7f9;--plus:#006f70;--minus:#9f4b19;--neutral:#b9c1cc;--past:#9ba9bc;--good:#006d59;--bad:#ae3d27;--indigo:#424fb3;--ref:#edf1ff;--halo:#fff}
* {box-sizing:border-box}
html {font-family:system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--ink);font-size:14px;font-variant-numeric:tabular-nums}
body {max-width:1280px;margin:0 auto;padding:22px clamp(10px,3vw,36px) 30px;line-height:1.55}
button[data-depth][aria-pressed=true] {background:var(--ref);border-color:var(--indigo);color:var(--indigo)}
h1,h2,p,ol,figure {margin:0}
h1 {font-size:clamp(20px,2.5vw,26px);font-weight:650;letter-spacing:.01em;margin:2px 0}
h2 {font-size:17px;font-weight:620}
small,.fine,figcaption {font-size:12px;color:var(--muted)}
p {overflow-wrap:anywhere}
button,input {font:inherit;cursor:pointer;accent-color:var(--indigo);color:inherit}
button {border:1px solid var(--line);border-radius:8px;background:var(--card);padding:6px 12px;font-size:13px}
button:hover:not(:disabled) {border-color:var(--indigo)}
button:disabled {opacity:.42;cursor:default}
:focus-visible {outline:3px solid var(--indigo);outline-offset:2px}
[hidden] {display:none!important}
.row {display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.between {justify-content:space-between}
.brand {font:600 11px/1.6 ui-monospace,monospace;color:var(--indigo);letter-spacing:.16em}
header {margin-bottom:16px}
nav {display:flex;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:3px;gap:2px}
nav button {border:none;background:transparent;padding:7px 15px}
nav button[aria-pressed=true] {background:var(--ref);color:var(--indigo);font-weight:650}
.sheet {background:var(--card);border:1px solid var(--line);border-radius:15px;padding:16px 18px}
.counter {color:var(--indigo);font-size:21px;line-height:1.3;font-weight:670;min-width:2ch;text-align:center;display:inline-block}
#phase {font-size:13px;color:var(--muted)}
#rounds {position:relative;flex:1;min-width:160px;height:54px;display:flex;align-items:center}
#bars {width:100%;height:28px;display:block}
#rounds input {margin:0;width:100%;height:100%;position:absolute;inset:0;appearance:none;-webkit-appearance:none;background:transparent;touch-action:pan-y}
#rounds input::-webkit-slider-runnable-track {height:46px;background:transparent}
#rounds input::-webkit-slider-thumb {appearance:none;-webkit-appearance:none;width:11px;height:46px;background:var(--indigo);border:2px solid var(--halo);box-shadow:0 0 0 1px var(--indigo);border-radius:8px}
#rounds input::-moz-range-thumb {width:8px;height:42px;background:var(--indigo);border:2px solid var(--halo);box-shadow:0 0 0 1px var(--indigo);border-radius:8px}
.ab {font:600 12px/15px ui-monospace,monospace;color:var(--muted)}
.jump {display:grid;grid-template-columns:60fr 20fr 20fr;margin-left:17px;gap:3px}
.jump button {font-size:12px;padding:3px 0;background:var(--wash);color:var(--muted);border-color:transparent;border-radius:4px}
.jump button[aria-current=true] {background:var(--ref);color:var(--indigo);font-weight:600}
.jump button span {margin-left:5px}
.legend {display:inline-flex;gap:10px;align-items:center;flex-wrap:wrap}
.legend i {font-style:normal;display:inline-flex;align-items:center;gap:4px}
.marker {display:inline-block;width:8px;height:8px;border-radius:2px;background:currentColor;flex:none}
.plus {color:var(--plus)}.minus {color:var(--minus)}
.zero {color:var(--neutral);width:5px;height:5px}
.round {border-radius:50%}
.good {color:var(--good)}.bad {color:var(--bad)}.pass {color:var(--past)}
#modelLine {padding:13px 2px 9px}
#people {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;align-items:start}
.badge {display:flex;align-items:center;justify-content:center;width:28px;height:28px;border-radius:50%;background:var(--ref);color:var(--indigo);font-size:15px;font-weight:650}
.person:nth-child(2) .badge {color:var(--plus);background:color-mix(in srgb,var(--plus) 9%,var(--card))}
.kind {font-size:12px;color:var(--muted)}
.verdict {font-size:13px;font-weight:600}
.qa {padding:11px 0 12px;min-height:82px}
.qa .q {font-size:16px;font-weight:560;margin-bottom:4px}
.qa .a {font-size:13px;color:var(--muted)}
.maps {display:grid;grid-template-columns:6fr 1fr 12fr 1.7fr 12fr 1fr 6fr;align-items:center;text-align:center;gap:1px;padding:13px 0 10px;border-block:1px solid var(--line)}
.maps figure {min-width:0}
.maps figure svg {width:100%;display:block;aspect-ratio:1/1;border-radius:6px;background:var(--wash);border:1px solid var(--line)}
.maps .pick {cursor:crosshair;touch-action:pan-y}
.arrow {font:500 13px/1 system-ui;color:var(--muted);padding-bottom:39px}
figcaption {margin-top:6px;white-space:nowrap;line-height:1.4}
figcaption span {display:block;font-size:11px}
.targets {padding-top:11px}
.gold {padding:8px 10px;border-radius:8px;background:var(--wash);margin-top:5px;font-size:13px;min-height:48px}
.gold p+p {margin-top:5px}
.ranked {list-style:none;padding:0;margin-top:5px}
.ranked li {display:grid;grid-template-columns:19px minmax(0,1fr) 47px;gap:6px;align-items:start;padding:7px 0;font-size:13px}
.ranked li+li {border-top:1px solid var(--line)}
.ranked li small {text-align:right}
.order {font-weight:650;color:var(--muted)}
.ranked li.correct .order,.rank {color:var(--good);font-weight:650}
.ranked li.correct p {color:var(--good)}
.hint {margin-top:10px}
#results p {margin-top:7px}
.scroll {overflow-x:auto}
table {width:100%;border-collapse:collapse;text-align:right;font-size:13px;margin:14px 0 6px;white-space:nowrap}
th,td {padding:10px 8px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child {text-align:left}
th {font-weight:550;color:var(--muted)}
th button {font-size:12px;border:0;padding:3px 0;color:inherit;white-space:nowrap}
th button[aria-pressed=true] {color:var(--indigo);font-weight:600}
td {min-width:75px}
td:first-child {min-width:135px;white-space:normal}
td .bar {display:block;height:3px;background:var(--line);margin-top:5px;border-radius:4px;overflow:hidden}
td .bar span {display:block;height:100%;background:var(--past)}
td.on .bar span {background:var(--indigo)}
td.on {color:var(--indigo);font-weight:650}
@media(max-width:900px){#people{grid-template-columns:minmax(0,1fr)}.maps{max-width:590px;margin-inline:auto}.qa{min-height:0}}
@media(max-width:560px){body{padding-top:12px}.sheet{padding:12px 10px}.jump button span{display:none}header{gap:7px}.row{gap:6px}nav button{padding:6px 11px}button{padding:6px 9px}.maps{grid-template-columns:6fr 1.5fr 12fr 1.6fr 12fr 1.5fr 6fr}.arrow{font-size:11px}figcaption{font-size:11px}#timeLegend{width:100%;justify-content:flex-end}.ranked li{font-size:12px}.gold{min-height:0}.qa .q{font-size:15px}}
@media(pointer:coarse){button{min-height:42px}#rounds input::-webkit-slider-thumb{width:14px}}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#10161f;--card:#18212d;--ink:#e6edf5;--muted:#abbacf;--line:#334354;--wash:#131b25;--plus:#54d0be;--minus:#f2a15c;--neutral:#48596d;--past:#718198;--good:#62d5b1;--bad:#ff937f;--indigo:#afb9ff;--ref:#2a3552;--halo:#1a2232}}
</style>
<body>
<header class="row between">
 <div><p class="brand">SILIN RESEARCH / 28</p><h1>认知快照与记忆召回</h1></div>
 <nav aria-label="观察方式"><button aria-pressed="true" aria-controls="explore">逐轮观察</button><button aria-pressed="false" aria-controls="results">整体对照</button></nav>
</header>
<main id="explore">
 <section class="sheet" aria-label="选择对话轮次">
  <div class="row between">
   <div class="row"><button id="prev" aria-label="上一轮">←</button><span><span class="counter" id="num">81</span> / 100</span><button id="next" aria-label="下一轮">→</button><span id="phase" aria-live="polite"></span></div>
   <div class="legend fine" id="timeLegend"><i><b class="marker good"></b>答对</i><i><b class="marker bad"></b>答错</i><i><b class="marker pass"></b>不计分</i></div>
  </div>
  <div class="row" style="flex-wrap:nowrap"><div class="ab">A<br>B</div><div id="rounds"><svg id="bars" viewBox="0 0 1000 28" preserveAspectRatio="none" aria-hidden="true"></svg><input id="step" type="range" min="1" max="100" value="81" aria-label="对话轮次"></div></div>
  <div class="jump"><button data-start="1">1–60<span>训练</span></button><button data-start="61">61–80<span>验证</span></button><button data-start="81">81–100<span>盲测</span></button></div>
  <p class="fine hint">前 80 轮以训练后的权重重演。第 81–100 轮各自从第 80 轮分叉，彼此看不到答案。</p>
 </section>
 <div class="row between" id="modelLine"><span class="fine" id="model"></span><div class="row" role="group" aria-label="内部传播步数"><span class="fine">观察传播</span><button data-depth="1">第 1 步</button><button data-depth="2">第 2 步</button><button data-depth="3">第 3 步</button></div><span class="legend fine"><i><b class="marker plus round"></b>+1</i><i><b class="marker zero round"></b>0</i><i><b class="marker minus"></b>−1</i></span></div>
 <div id="people" aria-label="两位个体的对照"></div>
 <p id="kernel" class="fine hint"></p>
 <p class="fine hint">当前快照取自本轮开始时。传播图在读入提问后、读入回答前生成。切换步数只改变中间活动图，读出与候选始终取第 3 步。参考回复来自模拟语料。候选按拒答前的分数排序，绿色标记参考记录。</p>
</main>
<main id="results" class="sheet" hidden>
 <h2>盲测对照 · 多个随机种子的均值</h2>
 <p class="fine">同一对模拟个体，各自回答 16 个有依据的问题和 4 个无匹配问题。点击列名可按该指标降序排列。</p>
 <div class="scroll"><table><thead><tr id="head"><th scope="col">方法</th></tr></thead><tbody id="body"></tbody></table></div>
 <p class="fine">前 1、前 3 和 MRR 按有匹配问题的原始排名计算。MRR 为首个正确答案排名倒数的平均值。正确拒答只看无匹配问题，综合准确率同时考虑选对和拒答。</p>
 <p class="fine">双人双对只看 16 道有匹配的问题，统计同一题在 A 和 B 的原始排序中都将正确经历排第一的比例，不考虑拒答。逐轮观察使用一个代表种子，单次结果可能与均值不同。</p>
</main>
<noscript>请允许本地 JavaScript 运行以查看快照。</noscript>
<script id="records" type="application/json">__RUN_DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('records').textContent);
const $=id=>document.getElementById(id);
const el=(tag,cls,txt)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(txt!=null)e.textContent=txt;return e};
const add=(p,...kids)=>{p.append(...kids);return p};
const make=(tag,vals)=>{const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(vals))e.setAttribute(k,v);return e};
const labels={fact:'新增记录',filler:'背景对话',ask:'有匹配',none:'无匹配'};
const isTest=r=>r.kind==='ask'||r.kind==='none';
const people=['A','B'], jump=[...document.querySelectorAll('[data-start]')];
const tabs=[...document.querySelectorAll('nav button')];
tabs.forEach((button,i)=>button.addEventListener('click',()=>{tabs.forEach((b,j)=>{b.setAttribute('aria-pressed',String(i===j));$(b.getAttribute('aria-controls')).hidden=i!==j})}));
const radius=(data.kernel-1)/2;
let steps=data.steps;
const depthBtns=[...document.querySelectorAll('[data-depth]')];
depthBtns.forEach(b=>b.addEventListener('click',()=>{steps=Number(b.dataset.depth);show(Number($('step').value))}));
const pct=x=>(x*100).toFixed(1)+'%';
const cell={x:6,y:6};
const outlines=[];
function highlight(x,y){
 cell.x=Math.max(0,Math.min(11,x));cell.y=Math.max(0,Math.min(11,y));
 for(const {box,ring,svg} of outlines){
   const r=radius*steps,l=Math.max(0,cell.x-r),t=Math.max(0,cell.y-r);
   box.setAttribute('x',10*l+.6);box.setAttribute('y',10*t+.6);
   box.setAttribute('width',10*(Math.min(12,cell.x+r+1)-l)-1.2);
   box.setAttribute('height',10*(Math.min(12,cell.y+r+1)-t)-1.2);
   ring.setAttribute('x',10*cell.x+.5);ring.setAttribute('y',10*cell.y+.5);
   svg.setAttribute('aria-label','传播图，选中第'+(cell.y+1)+'行第'+(cell.x+1)+'列。方向键移动');
 }
 $('kernel').textContent='选中传播图的第 '+(cell.y+1)+' 行、第 '+(cell.x+1)+' 列。点击网格或用方向键移动。每步邻域 '+data.kernel+'×'+data.kernel+'，走 '+steps+' 步，边缘补零。虚框为当前快照上理论可影响该点的区域，未测实际贡献。';
}
function matrix(vals,n,name,pick=false){
 const svg=make('svg',{viewBox:'0 0 '+(10*n)+' '+(10*n),role:'img','aria-label':name});
 let counts=[0,0,0];
 vals.forEach((v,i)=>{
  counts[v+1]++;const x=i%n*10+5,y=Math.floor(i/n)*10+5;
  if(v===-1){svg.append(make('rect',{x:x-3.9,y:y-3.9,width:7.8,height:7.8,rx:1.6,fill:'var(--minus)'}),make('path',{d:'M'+(x-2.2)+' '+y+'h4.4',stroke:'var(--card)','stroke-width':1.2}))}
  else svg.append(make('circle',{cx:x,cy:y,r:v?3.9:1.55,fill:v?'var(--plus)':'var(--neutral)'}));
 });
 const title=make('title',{});title.textContent=name+'，正 '+counts[2]+'，零 '+counts[1]+'，负 '+counts[0];svg.append(title);
 if(pick){
   svg.setAttribute('class','pick');svg.setAttribute('tabindex','0');
   svg.addEventListener('click',ev=>{const box=svg.getBoundingClientRect();highlight(Math.floor(12*(ev.clientX-box.left)/box.width),Math.floor(12*(ev.clientY-box.top)/box.height))});
   svg.addEventListener('keydown',ev=>{const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowDown:[0,1],ArrowUp:[0,-1]}[ev.key];if(delta){ev.preventDefault();highlight(cell.x+delta[0],cell.y+delta[1])}});
 }
 return {svg,fig:add(el('figure'),svg,add(el('figcaption',null,name),el('span',null,n+'×'+n)))};
}
function panel(who,r){
 const card=el('article','person sheet');
 card.setAttribute('aria-label','个体 '+who);
 const test=isTest(r);
 const status=!test?'不计分':r.abstain?(r.hit?'正确拒答':'误拒'):(r.hit?'首选命中':r.kind==='none'?'误指':'首选未命中');
 const header=add(el('div','row between'),add(el('div','row'),el('span','badge',who),el('span','kind',labels[r.kind])),el('span','verdict '+(!test?'':r.hit?'good':'bad'),status));
 const qa=add(el('div','qa'),el('p','q',r.user),el('p','a','参考回复　'+r.reply));
 const input=matrix(r.input,6,'输入'),before=matrix(r.before,12,'当前快照'),after=matrix(r.steps[steps-1],12,'传播 '+steps+'/3',true),key=matrix(r.key,6,'读出');
 const box=make('rect',{fill:'none',stroke:'var(--indigo)','stroke-width':1.2,'stroke-dasharray':'3 2'}),ring=make('rect',{fill:'none',width:9,height:9,rx:1.5,stroke:'var(--indigo)','stroke-width':1.5});
 before.svg.append(box);after.svg.append(ring);outlines.push({box,ring,svg:after.svg});
 const arrow=()=>el('span','arrow','→');
 const maps=add(el('div','maps'),input.fig,el('span','arrow','+'),before.fig,arrow(),after.fig,steps===3?arrow():el('span','arrow','…'),key.fig);
 add(card,header,qa,maps);
 if(!test){card.append(el('p','fine hint',r.kind==='fact'?'本轮提供新的记忆候选。':'背景对话参与历史，不作为记忆候选。'));return card}
 const targets=el('div','targets');
 const rank=r.kind==='none'?'应拒答':r.rank==null?'未找到':('原始排名第 '+r.rank);
 const gold=el('div','gold');for(const txt of r.gold.length?r.gold:['无匹配记录'])gold.append(el('p',null,txt));
 const top=el('ol','ranked');
 r.top.forEach((c,i)=>{
  const match=r.gold.includes(c.text)||r.rank===i+1;
  const li=add(el('li',match?'correct':''),el('span','order',String(i+1)),el('p',null,c.text),el('small',null,Number(c.score).toFixed(3)));
  top.append(li);
 });
 add(targets,add(el('div','row between'),el('span','fine','参考记录'),el('span','fine',rank)),gold);
 if(r.top.length)add(targets,add(el('div','row between hint'),el('span','fine','检索候选'),el('span','fine','分数')),top);
 return add(card,targets);
}
function show(t){
 depthBtns.forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.depth===steps)));
 const s=Math.max(1,Math.min(100,t)),stage=s<=60?0:s<=80?1:2;
 $('step').value=s;$('num').textContent=String(s).padStart(2,'0');
 $('phase').textContent=['训练回放','验证回放','独立盲测'][stage];
 $('prev').disabled=s===1;$('next').disabled=s===100;
 jump.forEach((b,i)=>b.setAttribute('aria-current',String(stage===i)));
 outlines.length=0;$('people').replaceChildren(...people.map(p=>panel(p,data.rows[p][s-1])));
 highlight(cell.x,cell.y);
}
$('model').textContent='模拟对话 · 代表种子 · '+data.model;
people.forEach((p,k)=>data.rows[p].forEach((r,i)=>{
 $('bars').append(make('rect',{x:i*10+1,y:k*15,width:8,height:13,rx:1.5,fill:'var(--'+(isTest(r)?r.hit?'good':'bad':'past')+')'}));
}));
jump.forEach(b=>b.addEventListener('click',()=>show(Number(b.dataset.start))));
$('prev').addEventListener('click',()=>show(Number($('step').value)-1));
$('next').addEventListener('click',()=>show(Number($('step').value)+1));
$('step').addEventListener('input',e=>show(Number(e.target.value)));
const metrics={r1:'前 1',r3:'前 3',mrr:'MRR',reject:'正确拒答',acc:'综合准确率',pair:'双人双对'};
const sorts=[];
function sortBy(metric){
 const list=data.summary.slice(); if(metric)list.sort((a,b)=>b[metric]-a[metric]);
 for(const [name,btn] of sorts)btn.setAttribute('aria-pressed',String(name===metric));
 $('body').replaceChildren();
 for(const r of list){
   const row=add(el('tr'),el('td',null,r.name));
   for(const key of Object.keys(metrics)){
     const value=r[key],cell=el('td',metric===key?'on':'',key==='mrr'?value.toFixed(3):pct(value));
     const bar=el('span');bar.style.width=pct(value);cell.append(add(el('span','bar'),bar));row.append(cell)
   }
   $('body').append(row)
 }
}
for(const [key,label] of Object.entries(metrics)){
 const btn=el('button',null,label);btn.addEventListener('click',()=>sortBy(key));sorts.push([key,btn]);$('head').append(add(el('th'),btn))
}
sortBy(null);show(81);
</script>
</body>
</html>
'''


def render(data):
    data.setdefault("kernel", 5)
    data.setdefault("steps", 3)
    if not data["summary"]:
        raise ValueError("missing summary")
    for who in ("A", "B"):
        rows = data["rows"][who]
        if len(rows) != 100:
            raise ValueError(f"{who} has {len(rows)} rows")
        for i, row in enumerate(rows, 1):
            for key, size in (("input", 36), ("key", 36), ("before", 144), ("after", 144)):
                if len(row[key]) != size or not set(row[key]) <= {-1, 0, 1}:
                    raise ValueError(f"unexpected {who} {i} {key}")
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return HTML.replace("__RUN_DATA__", raw.replace("<", r"\u003c"))


if __name__ == "__main__":
    source = HERE / "results" / "frames.json"
    target = HERE / "index.html"
    target.write_text(render(json.loads(source.read_text(encoding="utf-8"))), encoding="utf-8")
    print(target.name, target.stat().st_size, "bytes")
