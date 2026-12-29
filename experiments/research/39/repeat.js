'use strict'
// 独立第三批。用同一世界函数直接跑两次，不读取前两批的派生事件表。
const S=require('./world'),T=require('./pool'),M=require('./base/network'),R=require('./base/run')
const assert=require('node:assert/strict')
const ids=Array.from({length:32768},(_,i)=>i+20001)
const find=(x,y)=>{const j=x.findIndex((s,i)=>s!==y[i]);return j<0?null:j}
function make(id,birth,early){
  const actions=[],bodies=[],plans=[],records=[],purple=[],picked=[],vis=[]
  const a={both:0,bp:0,bg:0,pick:0,intent:0,eaten:0,food:0,sleep:0,dist:0,n:0}
  let good
  const body=(u,r)=>[u.b.p,u.b.d,u.b.E,u.b.P,u.n,r?.act,r?.hit,r?.dose,r?.blocked]
  const {data}=S.run(id,'t45m24',{adultCamera:age=>early&&age<45?'all':'off',until:birth+350,
    probe:({t,w,parent:p,child:c,pr,cr,data:r})=>{
      if(!t)good=w.good
      if(t<birth)return
      const d=t-birth
      bodies.push([body(p,pr),body(c,cr),r.release])
      actions.push(pr.act)
      vis.push(p.eye.pos)
      if(d>0&&pr.hit===3)purple[d]=[p.b.p,pr.dose]
      if(d>45){
        a.eaten+=+(pr.hit===3);a.food+=+(pr.hit===good)
        a.sleep+=+(pr.act==='Z');a.dist+=+pr.moved
      }
    },
    watch:({t,a:p,f,pick,scores})=>{
      if(t<birth)return
      const d=t-birth+1,u=f.options[pick.chosen],i=p.n-1
      assert.equal(!!f.point,early&&d<=45)
      const type=o=>o.kind===3?'P':o.kind===good?'G':o.kind?'B':o.seq
      const cat=type(u),dual=f.options.some(o=>o.kind===3)&&f.options.some(o=>o.kind===good)
      plans[d]=u.seq;picked[d]=cat
      if(d<=45)return
      a.both+=+dual;a.bp+=+(dual&&cat==='P');a.bg+=+(dual&&cat==='G')
      a.pick+=+(cat==='P');a.intent+=+(cat==='P'&&pick.reason==='评分');a.n++
      // 遮蔽后视觉通道恒为零，除视觉通道以外，只有体力读出会更新。
      records[d]={f,i,seed:p.motion,w:p.net.slice(M.B,M.B+M.H),pick,cat,top:type(f.options[R.best(scores)]),dual}
    }})
  assert.equal(data.birth,birth);assert(data.release>=birth+45);assert.equal(bodies.length,351)
  const line=Array.from({length:351},(_,i)=>plans[i]??'')
  return {actions,bodies,line,records,purple,picked,vis,a}
}
function experiment(id,birth){
  const x=make(id,birth,true),y=make(id,birth,false)
  const route=find(x.line,y.line),act=find(x.actions,y.actions)
  const out={id,birth,route,act,early:x.a,hidden:y.a}
  const stop=route||351
  assert.deepEqual(x.bodies.slice(0,stop),y.bodies.slice(0,stop))
  assert(x.vis.slice(0,45).every(s=>s>=0));assert(x.vis.slice(45).every(s=>s===-1))
  assert(y.vis.every(s=>s===-1))
  if(!route||route<=45)return out
  const u=x.records[route],v=y.records[route]
  assert.deepEqual(u.f,v.f);assert.equal(u.i,v.i);assert.equal(u.seed,v.seed)
  const A=require('./prior')
  const choose=(q,z)=>R.choose(q.f,R.predict(q.f,A.model(z.w)),q.seed,q.i)
  assert.deepEqual(choose(u,v),v.pick);assert.deepEqual(choose(v,u),u.pick)
  const contacts=z=>z.purple.flatMap((q,i)=>i>=route&&i<route+45?[[i,...q]]:[])
  const sameFirst=z=>z.line[route][0]
  out.first={to:u.cat,from:v.cat,toWhy:u.pick.reason,fromWhy:v.pick.reason,
    top:u.top,otherTop:v.top,dual:u.dual,actNow:sameFirst(x)!==sameFirst(y),
    length:Math.min(45,351-route),seenHits:contacts(x),offHits:contacts(y)}
  assert.equal(out.first.actNow,route===act)
  return out
}
function check(id){
  const r=S.run(id,'t45m24',{screen:true}).data
  return r.birth?experiment(id,r.birth):{id,birth:null}
}
if(require.main===module)T.run(__filename,ids,check,out=>{
  T.rows('results/repeat.jsonl',out)
  console.log('Extra maps',out.length,'families',out.filter(x=>x.birth).length)
})
module.exports={check,experiment}
