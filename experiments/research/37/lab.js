// 离线页从同一份源文件构建。地图索引只用于快速选例，所有动作都现场计算。
function setupOfflineLab(){
const engine=load('world')
const byId=id=>document.getElementById('lab-'+id)
const map=byId('id'),mode=byId('mode'),rate=byId('speed'),calc=byId('calc')
const shadow=byId('shadow'),jump=byId('diff'),readout=byId('here')
let alone=null,split=-1
function syncReference(s){
  alone=s.birth===null?null:engine.run(s.id,s.mode,{chargeOnly:true,trace:true}).trace.frames
  split=alone?s.frames.findIndex(([p],i)=>p[0]!==alone[i][0][0]||p[1]!==alone[i][0][1]):-1
  if(!alone)shadow.checked=false
  shadow.disabled=!alone
  jump.disabled=split===-1
  jump.textContent=split<0?(alone?'路径一致':'未触发'):'首次分路 · 第 '+split+' 拍'
  readout.hidden=!shadow.checked
  picture()
}
compareFrame=(pair,u)=>{
  if(!shadow.checked||!alone)return
  const obs=alone[t][0],next=alone[t+1]?.[0]||obs
  const xy=position(coords(obs[0]),coords(next[0]),u)
  g.save()
  g.lineWidth=.075;g.setLineDash([.15,.13]);g.strokeStyle=colors.fg
  g.strokeRect(xy[0]-.56,xy[1]-.56,1.12,1.12);g.restore()
  if(!u){
    const dir='东南西北'
    const name=b=>b[7]?'前路被挡':b[6]?('触球 '+(b[6]>0?'+':'')+b[6]):act[b[4]]
    const fmt=b=>b[2].toFixed(2)+' 点，朝'+dir[b[1]]+'，'+name(b)
    readout.textContent='有幼崽组亲代 '+fmt(pair[0])+'　｜　扣费对照 '+fmt(obs)
  }
}
shadow.onchange=()=>{readout.hidden=!shadow.checked;picture()}
jump.onclick=()=>{if(split<0)return;shadow.checked=true;readout.hidden=false;seek(split)}
const describeResult=s=>{
  const r=s.stats
  if(r.birth===null)return r.firstEntry===null?
    '第 250 至 650 拍，亲代没有迈进中心。这个世界只有亲代。':
    '亲代在开放期走进中心 '+r.entries+' 次，体力都不足 60，未付费。'
  const release=r.release===r.birth?'出生时就独立。':
    '共同走了 '+r.moves+' 步，第 '+r.release+' 拍结束跟随，幼崽还剩 '+r.childE.toFixed(2)+' 点。'
  const f=r.firstGain===null?'观察结束时仍未自行补能。':'独立后第 '+r.firstGain+' 拍第一次自行补能。'
  return '第 '+r.birth+' 拍，亲代体力从 '+r.paidFrom.toFixed(2)+' 变为 '+r.after.toFixed(2)+'，幼崽获得 52 点。'+release+f
}
whenOpen=s=>{
  if(map.valueAsNumber!==s.id)map.value=String(s.id)
  mode.value=s.mode
  byId('event').textContent=describeResult(s)
  byId('key').textContent=s.id+' 号  ·  '+names[s.mode]
  syncReference(s)
}
function calculate(keepTime=false){
  if(!map.reportValidity())return
  const id=map.valueAsNumber,k=mode.value
  const prev=keepTime&&id===scene.id?t:null
  const label=id+' 号 · '+names[k]
  custom=pack(engine,id,k,label)
  if(!select.querySelector('option[value="-1"]'))select.add(new Option(label,'-1'))
  select.querySelector('option[value="-1"]').textContent=label
  open(-1,prev)
}
calc.addEventListener('submit',e=>{e.preventDefault();calculate(false)})
mode.addEventListener('change',()=>calculate(true))
rate.addEventListener('change',()=>{speed=Number(rate.value);then=0})
byId('born').onclick=()=>{
  const current=map.valueAsNumber||scene.id
  map.value=String(births.find(i=>i>current)||births[0])
  calculate(false)
}
byId('skip').onclick=()=>{map.value='134';calculate(false)}
byId('window').onclick=()=>seek(250)
byId('reset').onclick=()=>seek(0)
whenOpen(scene)
}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',setupOfflineLab,{once:true})
else setupOfflineLab()
