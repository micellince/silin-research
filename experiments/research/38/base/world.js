// 第 27 轮的边界。私有世界只参与感知和结算。任何候选都在行动前产生。
'use strict'
const W=require('./original24.js'),L=require('./lab26.js')
const names=['','A','B','紫']
function create(seed){
  const w=L.make(seed),ready=new Int32Array(W.W*W.H)
  for(const q of w.purple)ready[q]=L.FIRST
  const b={p:w.start,d:w.orient,t:0,E:W.START,P:0,ready}
  return {w,b,m:memory()}
}
function memory(){
  // 长期存档和本次清醒期间的增量。睡眠合并增量，不额外添一份样本。
  const blank=()=>({n:0,sum:0,win:0,loss:0})
  const archive=[blank(),blank(),blank()],fresh=[blank(),blank(),blank()]
  const last=[null,null,null]
  let prev=null
  const queue=()=>fresh.reduce((s,x)=>s+x.n,0)
  const add=(a,b)=>({n:a.n+b.n,sum:a.sum+b.sum,win:a.win+b.win,loss:a.loss+b.loss})
  function record(t,seq,k,raw,change){
    prev={seq,k,raw,change}
    if(seq==='Z'){
      for(let i=0;i<3;i++){
        archive[i]=add(archive[i],fresh[i]);fresh[i]=blank()
      }
    }
    if(!k)return
    const f=fresh[k-1]
    f.n++;f.sum+=raw;f.win+=+(raw>0);f.loss+=+(raw<0)
    last[k-1]={t,raw}
  }
  function get(t){
    const mem=archive.map((a,i)=>{
      const f=fresh[i],x=add(a,f),r=last[i]
      return {...x,mean:x.n?x.sum/x.n:0,pending:{...f},age:r?t-r.t:null,last:r?r.raw:0}
    })
    return {mem,queue:queue(),previous:prev?{...prev}:null}
  }
  return {record,get,queue}
}
// 只列出局部传感器提供的候选。空地和墙是可见事实，未看见的格子留空。
// 坐标以自己为中心。没有已知短路线的球仍在 cells 中。
function fromEye(eye,E,P,t,m){
  const {mem,queue,previous}=m.get(t)
  const cells=eye.visible.map(({a,b,wall})=>({a,b,kind:wall?-1:0}))
  const options=[]
  for(const o of eye.objects){
    const cell=cells.find(c=>c.a===o.a&&c.b===o.b)
    cell.kind=o.kind
    if(o.seq)options.push({a:o.a,b:o.b,kind:o.kind,seq:o.seq,cost:o.cost,duration:o.seq.length,name:'去'+names[o.kind]+'球 ('+o.a+','+o.b+')'})
  }
  const push=(seq,name,cost,duration=1)=>options.push({seq,name,cost,duration,a:null,b:null,kind:0})
  if(eye.can&&!eye.objects.some(o=>o.a===1&&!o.b))push('F','前进',1)
  push('L','左转',.64);push('R','右转',.64);push('S','停留',.4);push('Z','小睡',2.4,6)
  const msg=previous?previous.seq+' · '+(previous.k?names[previous.k]+'球 '+(previous.raw>0?'+':'')+previous.raw:previous.seq==='Z'?'睡眠整理':previous.seq==='X'?'恢复活动':'未触球')+' · 体力变化 '+(previous.change>0?'+':'')+previous.change.toFixed(2):'尚未行动'
  return {E,P,queue,t,prev:msg,previous,mem,cells,point:eye.point||null,can:eye.can,options}
}
module.exports={create,memory,fromEye}
