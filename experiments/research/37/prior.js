// 第 36 轮，个体能看到的只有 27 的快照。地图的真值只用于结算。
// 隐藏的繁衍规则放在 family.js。这里连生孩子所需的能量都不知道。
'use strict'
const W=require('./base/original24'), L=require('./base/lab26')
const V=require('./base/world'), M=require('./base/network'), Run=require('./base/run')
const original=Float64Array.from(require('./base/results/weights.json'))
const A0=72, T=1000, delta=0.002, base=()=>Array.from(original.slice(M.B,M.B+M.H))
const clip=x=>Math.max(0,Math.min(100,x))
// 每个键在各自的分区内唯一，混合后作为伪随机种子。个体拿不到这三把钥匙。
function seeds(id,g,exam=false) {
  const key=id*64+g+(exam?1<<20:0)
  return {map:W.mix(key+0x31000000),motion:W.mix(key+0x41000000),birth:W.mix(key+0x51000000)}
}
function inherit(prev,seed,scale=delta){
  return prev.map((v,j)=>v+scale*(2*W.roll(seed,j,135)-1))
}
function model(row){
  const w=original.slice()
  w.set(row,M.B)
  return w
}
function fresh(map,e){
  const ctx=V.create(map)
  ctx.b.E=e
  return ctx
}
function age(t,end){return .25+(end-.25)*(t/T)**3}
// 只在当前拍内收取行动费，终点不补完未来几拍。保持 27 的路网、触球和单拍结算顺序。
function step(ctx,o,end,odds,paint){
  const {w,b,m}=ctx, e0=b.E,t0=b.t
  let hit=0,dose=0,seq=''
  for(const a of o.seq==='Z'?'ZZZZZZ':o.seq){
    if(b.t>=T)break
    const cost=(a==='Z'?.4:W.costs[a])*age(b.t,end)
    if(a==='F'&&!w.wall[b.p+W.D[b.d]]){
      b.p+=W.D[b.d]
      if(w.kinds[b.p]&&b.ready[b.p]<=b.t){
        hit=w.kinds[b.p]
        dose=hit===3?L.amount(w.seed,b.t,b.p,odds):hit===w.good?W.GAIN:0
        b.ready[b.p]=b.t+1+W.WAIT
      }
    }else if(a==='L'||a==='R') b.d=(b.d+(a==='L'?3:1))%4
    b.E=clip(b.E-cost+dose)
    b.t++
    if(a==='Z'){
      seq='Z'
      if(b.t===t0+6)b.P=clip(b.P-26)
    }else{
      seq+=a;b.P=clip(b.P+1+.15*Math.min(10,m.queue())+(hit?2:0))
    }
    if(paint)paint(a,hit,dose)
    if(hit||!b.E)break
  }
  const partial=seq==='Z'&&b.t-t0<6
  m.record(b.t,partial?'S':seq,hit,dose,b.E-e0)
  return {hit,dose,short:!!(b.t===T&&b.t-t0<o.duration)}
}
function recover(ctx,paint){
  const {b,m}=ctx
  if(b.E!==0||b.t>=T)return 0
  const n=Math.min(4,T-b.t)
  for(let i=1;i<=n;i++){
    b.t++;b.P=clip(b.P+1)
    if(i===4)b.E=8
    if(paint)paint('X',0,0)
  }
  m.record(b.t,'X',0,0,b.E)
  return 1
}
// 预测后才读实际结果。对第一个输出的 32 个连接做归一化最小均方更新。
// 只给体力误差，没有“谁出生”、剩余寿命、子女数或达标门槛等目标。
function fit(w,f,o,actual,h,y) {
  M.forward(w,M.sparse(M.encode(f,o)),h,y)
  let scale=1
  for(const a of h)scale+=a*a
  const d=.02*(actual/100-y[0])/scale
  for(let j=0;j<h.length;j++)w[M.B+j]+=h[j]*d
}
function hash(sig,x){return Math.imul(sig^x,16777619)>>>0}
function life({map,motion},row,{e=A0,end=1.25,odds=L.settings.main,learn=true,trace=false,probe=null}={}){
  const ctx=fresh(map,e),{b,w}=ctx,weights=model(row),h=new Float64Array(M.H),y=new Float64Array(M.O)
  const frames=trace?[]:null
  const paint=trace?(a,k,d)=>frames.push([b.p,b.d,+b.E.toFixed(3),+b.P.toFixed(3),a,k,d]):null
  if(paint)paint('-',0,0)
  let n=0,empty=recover(ctx,paint),food=0,risk=0,nap=0,loss=0,updates=0,sig=2166136261
  while(b.t<T){
    const f=V.observe(ctx),ps=Run.predict(f,weights),u=Run.choose(f,ps,motion,n)
    const o=f.options[u.chosen],p=ps[u.chosen]
    // 可选探针由观察者持有，不改模型；记录相同动作下的输入与实际结果。
    const r=step(ctx,o,end,odds,paint)
    if(!r.short){
      loss+=Math.abs(p.energy-b.E);updates++
      if(learn)fit(weights,f,o,b.E,h,y)
      if(probe)probe(f,o,b.E,n,u.chosen)
    }
    if(r.hit===3)risk++
    if(r.hit===w.good)food++
    if(o.seq==='Z')nap++
    sig=hash(hash(hash(hash(sig,b.t),b.p),Math.round(10000*b.E)),u.chosen)
    n++
    empty+=recover(ctx,paint)
  }
  const out={e:b.E,n,empty,food,risk,nap,mae:loss/updates,updates:learn?updates:0,sig}
  if(trace)out.trace={map,wall:[...w.wall],kinds:[...w.kinds],good:w.good,frames}
  return {out,row:Array.from(weights.slice(M.B,M.B+M.H))}
}
module.exports={A0,T,delta,base,seeds,inherit,model,age,step,recover,fresh,life,fit}
