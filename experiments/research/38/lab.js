// 离线实验室。只保留当前编号的两条轨迹，两条都从第零拍重新运行。
// 回放本体先渲染。下面的实验控件位于它之后，等文档读完才挂载。
document.addEventListener('DOMContentLoaded',()=>{
const lab=id=>document.getElementById('lab-'+id)
const sim38=load('world'),network38=load('base/network')
let pair38=null,first38=null
function recalc(n){
  if(pair38&&pair38.all.id===n)return
  pair38={all:pack(sim38,network38,n),off:pack(sim38,network38,n,false,'off')}
  const t=pair38.all.frames.findIndex((f,i)=>f[0][2]!==pair38.off.frames[i][0][2])
  first38=t<0?null:t
}
function open38(n,t){
  if(!Number.isInteger(n)||n<1||n>2304){lab('error').textContent='地图编号范围是 1 到 2304。';return}
  lab('error').textContent=''
  recalc(n)
  const node=el('case')
  node.querySelector('[data-extra]')?.remove()
  if(!Array.from(node.options).some(v=>+v.value===n)){
    const opt=document.createElement('option')
    opt.value=String(n);opt.textContent=n+' 号 · 自选图';opt.setAttribute('data-extra','1')
    node.add(opt)
  }
  if(lab('id').valueAsNumber!==n)lab('id').value=String(n)
  state.cut=false
  const cur=pair38[lab('off').checked?'off':'all']
  activate(cur,t??cur.birth??0)
}
observe=(s,f,st,c,seen)=>{
  if(!pair38)return
  const {all,off}=pair38, t=st.t
  lab('head').textContent=s.id+' 号  /  '+(s.camera==='all'?'双方圆点感知开启':'双方的圆点信号关闭')
  lab('energy').textContent='亲代体力 '+f[0][3].toFixed(1)+(f[1]?'　幼崽体力 '+f[1][3].toFixed(1):'')
  lab('signal').textContent=!c?'尚未出生':st.cut?'回放裁切中，原始观测保持不变。':
    '圆点通道  '+(seen>=0?'第 '+(seen+1)+' 格亮起  /  80 格':'全零  /  80 格')+'　·　已学 '+c[7]+' 次位移'
  const prev=c?.[6]
  lab('forecast').textContent=prev?'上拍预计对方会走到我的旧位置，分数 '+prev[0].toFixed(1)+'%。实际'+(prev[1]?'跟进了。':'没有跟进。'):
    !c?'幼崽还没有自己的第一帧画面。':s.camera==='off'?'关闭信号后没有可学习的圆点位移。':
    t===s.birth?(st.who?'第一幅画面，正前方有一个圆点。':'上一拍这里是空地。这一拍，正前方多了一个圆点。'):'只在上一拍看到相邻圆点且自己成功前进时显示预测。'
  lab('pair').textContent=first38===null?'两条轨迹上，亲代的动作始终相同。':'亲代第一次动作不同在第 '+first38+' 拍，开启时'+move[all.frames[first38][0][2]]+'，关闭时'+move[off.frames[first38][0][2]]+'。'
  lab('now').textContent='第 '+t+' 拍　开启 · '+move[all.frames[t][0][2]]+'　关闭 · '+move[off.frames[t][0][2]]
  lab('jump').disabled=first38===null
  lab('family').textContent=s.birth?'第 '+s.birth+' 拍出生，同行 '+s.together+' 拍、移动 '+s.moves+' 步。第 '+(s.release+1)+' 拍开始各自行动。':
    s.reason==='miss'?'这一轮没有在有效时段重新进入中心。':'这一轮回到中心时体力不足。'
  el('born').textContent=s.camera==='all'?'出现':'出生'
}
lab('use').onsubmit=e=>{e.preventDefault();open38(lab('id').valueAsNumber)}
lab('another').onclick=()=>open38(births.find(v=>v>scene.id)??births[0])
lab('off').onchange=()=>open38(scene.id,state.t)
lab('jump').onclick=()=>{if(first38!==null)set(first38)}
lab('speed').onchange=()=>{period=Number(lab('speed').value);if(timer){stop();play()}}
lab('demo').onclick=()=>{
  lab('off').checked=false;state.who=0
  open38(66,612)
}
el('case').onchange=()=>open38(Number(el('case').value))
open38(5)
},{once:true})
