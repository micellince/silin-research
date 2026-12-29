'use strict'
// 判定、移动、结算分开，避免在同一拍中让后行动的一方先看到结果。
// prior.js 与 base/ 分别原样保留第 36、27 轮逻辑，便于对照复核。
const C = require('./prior'), W = require('./base/original24'), L = require('./base/lab26')
const V = require('./base/world'), M = require('./base/network'), R = require('./base/run')
const RULE = Object.freeze({open:250, close:650, transfer:2*W.GAIN, reserve:8, stop:C.T, ageRate:1.25})
const primary = {
  free:[0,0], t45:[45,0], t45m24:[45,24], t90:[90,0], duck:[90,24], t180:[180,0]
}
const modes={...primary,m24:[0,24]}
const clip = x => Math.max(0,Math.min(100,x))
const row = a => Array.from(a.net.slice(M.B,M.B+M.H))
const asSeed = id => {
  const p=C.seeds(10000+id,0), c=C.seeds(10000+id,1)
  return {map:p.map, parent:p.motion, child:c.motion, birth:c.birth, tie:W.mix(0x73000000+id)}
}
function enter(t,from,to,site,E){
  return from!==to && to===site && t>=RULE.open && t<=RULE.close &&
    E>=RULE.transfer+RULE.reserve
}
function ready(mode,age,moves) {
  return age>=modes[mode][0] && moves>=modes[mode][1]
}
function actor(body,memory,weights,motion){
  return {b:body,m:memory,net:C.model(weights),motion,n:0,updates:0,plan:null,
    h:new Float64Array(M.H),y:new Float64Array(M.O),empty:0,positive:0}
}
// 全世界的球只用世界时间。两个身体的年龄、困意、能耗和记忆各用自己的时间。
function intention(a,w,t){
  const {b,m}=a
  if(!a.plan){
    if(!b.E) a.plan={path:'XXXX',i:0,start:0}
    else {
      const eye=W.sense(w,{p:b.p,d:b.d,t,ready:b.ready})
      const f=V.fromEye(eye,b.E,b.P,b.t,m)
      const pick=R.choose(f,R.predict(f,a.net),a.motion,a.n++)
      const o=f.options[pick.chosen]
      a.plan={path:o.seq==='Z'?'ZZZZZZ':o.seq,i:0,start:b.E,f,o}
    }
  }
  const act=a.plan.path[a.plan.i]
  const dst=b.p+W.D[b.d]
  return {act,q:act==='F'&&!w.wall[dst]?dst:b.p,blocked:false}
}
// 两者可以交换空出的格子。站住的一方保留原位。争同一空地时用独立随机流判先后。
// 被挡的一方仍付前进费，结束本次路线，下一拍重新选择。
function resolve(p,c,x,y,t,seed){
  if(x.q!==y.q)return 0
  if(x.q===p||y.q!==c&&W.roll(seed,t,2)<.5){y.q=c;y.blocked=true;return 2}
  x.q=p;x.blocked=true;return 1
}
// 一拍的物理结算。仅自主前进允许触球。重生时钟由同一张数组维护。
function tick(a,w,t,x,passive=false){
  const {b,m}=a, before=b.p, {act,q,blocked}=x
  let hit=0,dose=0
  if(act==='X'){
    b.P=clip(b.P+1)
    if(a.plan.i===3)b.E=8
  }else{
    if(act==='F'){
      b.p=q
      if(!passive && before!==q && w.kinds[q] && b.ready[q]<=t) {
        hit=w.kinds[q]
        dose=hit===3?L.amount(w.seed,t,q,L.settings.main):hit===w.good?W.GAIN:0
        b.ready[q]=t+1+W.WAIT
      }
    }else if(act==='L'||act==='R') b.d=(b.d+(act==='L'?3:1))%4
    const fee=(act==='Z'?.4:W.costs[act])*C.age(b.t,RULE.ageRate)
    b.E=clip(b.E-fee+dose)
    if(act==='Z'){
      if(x.napEnd)b.P=clip(b.P-26)
    }else b.P=clip(b.P+1+.15*Math.min(10,m.queue())+(hit?2:0))
    if(!b.E)a.empty++
    if(dose>0)a.positive++
  }
  b.t++
  return {act,from:before,moved:b.p!==before,hit,dose,blocked,empty:act!=='X'&&!b.E}
}
function perform(a,w,t,x){
  x.napEnd=x.act==='Z'&&a.plan.i===5
  return tick(a,w,t,x)
}
// 一次选路可能持续几拍。亲代在途中付出的体力自然会进实际体力变化，
// 但网络得不到“出生成功”一类的额外训练目标。
function finish(a,r,stop){
  const {plan:s,b}=a
  s.i++
  if(!stop&&s.i<s.path.length&&!r.hit&&!r.blocked&&(b.E||r.act==='X'))return
  const seq=r.act==='X'?'X':r.act==='Z'?(s.i===6?'Z':'S'):s.path.slice(0,s.i)
  a.m.record(b.t,seq,r.hit,r.dose,b.E-s.start)
  if(s.o&&!(stop&&s.i<s.path.length)){
    C.fit(a.net,s.f,s.o,b.E,a.h,a.y)
    a.updates++
  }
  a.plan=null
}
function follow(a,w,t,parent,r){
  // 幼崽每次只移动一格。保持在亲代身后，转弯时仍走亲代刚离开的那一格。
  const x={act:r.moved?'F':r.act==='Z'?'Z':'S',q:r.moved?r.from:a.b.p,
    napEnd:r.act==='Z'&&parent.plan.i===5,blocked:false}
  if(x.act==='F'&&!W.D.includes(x.q-a.b.p))throw Error('Nonadjacent follower')
  const out=tick(a,w,t,x,true)
  a.b.d=W.D.indexOf(parent.b.p-a.b.p)
  if(a.b.d<0)throw Error('Lost parent during follow')
  // 自身的动作和体力可观测，亲代吃过哪颗球、结果如何不复制。
  a.m.record(a.b.t,r.act==='Z'&&!x.napEnd?'S':x.act,0,0,a.b.E-a.last)
  a.last=a.b.E
  return out
}
function newborn(p,r,s){
  const b={t:0,p:r.from,d:p.b.d,E:RULE.transfer,P:0,ready:p.b.ready}
  const c=actor(b,V.memory(),C.inherit(row(p),s.birth),s.child)
  c.last=b.E
  return c
}
function shot(a,r){
  // 保留原始数值，显示时只舍入一次。
  return a?[a.b.p,a.b.d,a.b.E,a.b.P,r?.act||'-',r?.hit||0,r?.dose||0,+!!r?.blocked]:null
}
function run(id,mode='t45m24',opts={}){
  if(!Object.hasOwn(modes,mode))throw Error('Unknown follow policy')
  const s=asSeed(id),{b,w,m}=C.fresh(s.map,C.A0)
  const parent=actor(b,m,C.base(),s.parent)
  const data={id,mode,entries:0,firstEntry:null,low:0,birth:null,paidFrom:null,after:null,
    release:null,together:0,moves:0,distinct:0,meals:0,at90:null,childE:null,childP:null,parentE:null,
    blocked90:0,firstGain:null,firstZero:null,positive90:0,zero90:0,positiveBeforeZero:null,
    c90:null,c270:null,p270:null,zero270:null,reason:null}
  let child=null
  const path=new Set()
  const trace=opts.trace?{site:w.start,wall:[...w.wall],kinds:[...w.kinds],good:w.good,frames:[]}:null
  const record=(t,pr,cr)=>{
    if(trace)trace.frames.push([shot(parent,pr),shot(child,cr)])
    if(opts.probe)opts.probe({t,s,w,parent,child,pr,cr,data})
  }
  const release=t=>{
    data.release=t
    data.childE=child.b.E; data.childP=child.b.P; data.parentE=b.E
    data.distinct=path.size
  }
  record(0,null,null)
  for(let t=0;t<RULE.stop;t++) {
    const u=t+1,paired=child!==null,attached=paired&&data.release===null
    const x=intention(parent,w,t)
    let y=null,cr=null
    if(paired&&!attached) {
      y=intention(child,w,t)
      const collision=resolve(b.p,child.b.p,x,y,t,s.tie)
      if(collision&&u-data.release<=90)data.blocked90++
    }
    const pr=perform(parent,w,t,x)
    if(paired){
      cr=attached?follow(child,w,t,parent,pr):perform(child,w,t,y)
      if(attached){
        data.together++;data.moves+=+cr.moved;data.meals+=+(pr.dose>0)
        path.add(child.b.p)
        if(data.together===90)data.at90=data.moves
        if(cr.empty){data.reason='depleted-before-release'}
        else if(ready(mode,child.b.t,data.moves))release(u)
      }else{
        const d=u-data.release
        if(cr.dose>0&&data.firstGain===null)data.firstGain=d
        if(cr.empty&&data.firstZero===null)data.firstZero=d
        if(d<=90){
          data.positive90+=+(cr.dose>0); data.zero90+=+cr.empty
          if(d===90){
            data.c90=child.b.E
            data.positiveBeforeZero=+(data.firstGain!==null&&(data.firstZero===null||data.firstGain<data.firstZero))
          }
        }
        finish(child,cr,u===RULE.stop)
      }
      if(child.b.t===270){
        data.c270=child.b.E;data.p270=b.E;data.zero270=child.empty
      }
    }else if(data.birth===null && !opts.off && pr.moved && b.p===w.start && u>=RULE.open&&u<=RULE.close){
      data.entries++
      data.firstEntry??=u
      if(enter(u,pr.from,b.p,w.start,b.E)){
        data.birth=u;data.paidFrom=b.E
        b.E-=RULE.transfer;data.after=b.E
        if(!opts.chargeOnly){
          child=newborn(parent,pr,s)
          path.add(child.b.p)
          if(ready(mode,0,0))release(u)
        }
      }else data.low++
    }
    finish(parent,pr,u===RULE.stop)
    if(child&&child.b.p===b.p)throw Error('Double occupation')
    record(u,pr,cr)
    // 跟随期体力不足就记录为未完成，不能把它当成一次成功独立。
    if(data.reason)break
  }
  if(!child)data.reason=data.birth!==null?'charge-only':data.entries?'insufficient':'miss'
  else if(data.release===null)data.reason??='still-attached'
  else if(data.c90===null)data.reason='short-horizon'
  data.parentEnd=b.E;data.parentZero=parent.empty
  data.childEnd=child?.b.E??null;data.childZero=child?.empty??null
  data.childN=child?.n??0;data.parentN=parent.n
  if(opts.final)opts.final({parent,child,w})
  return {data,trace}
}
module.exports={RULE,primary,modes,asSeed,enter,ready,resolve,run,row}
