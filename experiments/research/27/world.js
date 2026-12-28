// 第 27 轮的边界。私有世界只参与感知和结算。任何候选都在行动前产生。
'use strict'
const W=require('./original24.js'),L=require('./lab26.js')
const cap=x=>Math.max(0,Math.min(100,x))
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
  return {E,P,queue,t,prev:msg,previous,mem,cells,can:eye.can,options}
}
function observe({w,b,m}){
  return fromEye(W.sense(w,b),b.E,b.P,b.t,m)
}
// 反事实只改变两个感受通道。旧回放的 t 是已走完的步数。
// 第 26 轮从未睡过。只重建接触、行动和感知，不读取旧回放的未来。
function historical(seed=250017,t=710,P=30){
  const w=L.make(seed),m=memory(),{frames}=L.life(w,L.settings.main,'base',true)
  if(!frames[t]?.act)throw new RangeError('No decision at that time')
  for(let i=1;i<=t;i++){
    const before=frames[i-1],x=frames[i],seq=before.act.action
    // 是否接触来自原来一步前的眼睛。普通球的入口剂量用已发生的身体反馈恢复。
    const k=seq==='F'&&before.eye.can?before.eye.objects.find(o=>o.a===1&&!o.b)?.kind||0:0
    const raw=k===3?x.last.delta:k&&x.E>before.E-W.costs[seq]+1e-7?W.GAIN:0
    m.record(i,seq,k,raw,x.E-before.E)
  }
  const x=frames[t]
  return fromEye(x.eye,x.E,P,t,m)
}
// 每次动作完成后读取下一次身体状态。候选的预测过程不调用这个函数。
// 一个短程目标按局部规划一路走完。若提前耗尽或碰到临时复生的球，立刻结束该次选路。
function step(ctx,option,setting=L.settings.main){
  const {w,b,m}=ctx,start=b.E,t0=b.t
  let k=0,raw=0,seq=''
  if(option.seq==='Z'){
    seq='Z';b.t+=6;b.P=cap(b.P-26);b.E=cap(b.E-2.4)
  }else{
    for(const key of option.seq){
      const eye=W.sense(w,b)
      seq+=key
      if(key==='F'&&eye.can){
        b.p+=W.D[b.d]
        if(w.kinds[b.p]&&b.ready[b.p]<=b.t){
          k=w.kinds[b.p]
          raw=k===3?L.amount(w.seed,b.t,b.p,setting):k===w.good?W.GAIN:0
          b.ready[b.p]=b.t+1+W.WAIT
        }
      }else if(key==='L'||key==='R')b.d=(b.d+(key==='L'?3:1))%4
      b.E=cap(b.E-W.costs[key]+raw)
      b.P=cap(b.P+1+.15*Math.min(10,m.queue())+(k?2:0))
      b.t++
      if(k||!b.E)break
    }
  }
  m.record(b.t,seq,k,raw,b.E-start)
  return {energy:b.E,pressure:b.P,queue:m.queue(),empty:+(b.E===0),elapsed:b.t-t0}
}
// 耗尽是一次可逆的体力中断。这个微型世界假设可通过 4 拍被动休息动员 8 点。
// 恢复不会降低睡眠压力，也不能处理积压。没有给生命分配倒计时。
function recover({b,m}){
  if(b.E>0)return false
  b.E=8;b.t+=4;b.P=cap(b.P+4);m.record(b.t,'X',0,0,8)
  return true
}
module.exports={create,memory,fromEye,observe,historical,step,recover}
