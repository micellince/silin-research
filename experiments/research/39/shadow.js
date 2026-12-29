'use strict'
// 完整使用第 38 轮未加钩子的引擎，旁听者不能移动真实身体。
const assert=require('node:assert/strict'),S=require('./world38'),C=require('./prior')
const V=require('./base/world'),M=require('./base/network'),R=require('./base/run'),T=require('./pool')
const ids=T.jsonl('results/screen.jsonl').filter(r=>r.birth)
const plans=(actor,eye)=>{
  const f=V.fromEye(eye,actor.b.E,actor.b.P,actor.b.t,actor.m)
  f.pointBits=actor.eye.bits
  return f
}
function learnCopy(net){
  const w=net.slice(),h=new Float64Array(M.H),y=new Float64Array(M.O)
  return {w,train(f,o,E){C.fit(w,f,o,E,h,y)}}
}
function silent(f){return {...f,point:null,pointBits:null}}
function decide(f,w,actor,good){
  const ps=R.predict(f,w)
  const pick=R.choose(f,ps,actor.motion,actor.n)
  const o=f.options[pick.chosen]
  return {o,category:o.kind===3?'P':o.kind===good?'G':o.kind?'B':o.seq,reason:pick.reason}
}
function shadow(r){
  const {birth,id,phase}=r
  let natural,blind,frame,route,prev=0,first=null,firstLate=null,revision=0,bodyGap=0
  const read={n:0,offer:0,dual:0,diff:0,plus:0,minus:0,swap:0,noCross:0,actual:0}, track=[]
  const measures=[]
  let priorMemory=false,liveHits=0,paidE
  const {data,stats}=S.run(id,'t45m24',{measure:true,probe:({t,parent:a,w,child:c,pr})=>{
    const d=t-birth,b=a.b
    if(d<0)return
    if(!d){
      assert(c&&b.E===r.paidFrom-52)
      paidE=b.E
      natural=learnCopy(a.net);blind=learnCopy(a.net);prev=a.updates
      if(a.plan){frame=a.plan.f;route=a.plan.o;priorMemory=true}
    }
    if(d<=45&&a.updates!==prev){
      assert.equal(a.updates,prev+1)
      assert(frame&&route)
      natural.train(frame,route,b.E)
      blind.train(silent(frame),route,b.E)
      prev=a.updates;revision++
      frame=route=null
    }
    if(d===45){
      assert.deepEqual(natural.w,a.net)
      for(let j=0;j<M.H;j++)bodyGap+=(natural.w[M.B+j]-blind.w[M.B+j])**2
      bodyGap=Math.sqrt(bodyGap)
    }
    if(d>0&&d<=350){
      if(pr.hit===3)liveHits++
      measures.push(pr.act+(pr.hit||0))
    }
    if(d>=350||!b.E||a.plan)return
    const f=plans(a,a.sight)
    const current=decide(f,a.net,a,w.good)
    track.push([d+1,current.category,current.o.seq,current.reason])
    const pg=f.options.some(x=>x.kind===3),gg=f.options.some(x=>x.kind===w.good)
    if(!d){
      const higher=decide({...f,E:r.paidFrom},a.net,a,w.good)
      first={low:current.category,high:higher.category,purple:+pg,dual:+(pg&&gg)}
    }
    if(d<45){frame=f;route=current.o;return}
    // 两份试卷完全相同，当前都没有点，权重固定在共同经历 45 拍后的结果。
    const q=silent(f)
    const vis=decide(q,natural.w,a,w.good),off=decide(q,blind.w,a,w.good)
    read.n++;read.offer+=+pg;read.dual+=+(pg&&gg)
    read.actual+=+(vis.category==='P')
    if(vis.o.seq!==off.o.seq){
      read.diff++
      read.plus+=+(off.category!=='P'&&vis.category==='P')
      read.minus+=+(off.category==='P'&&vis.category!=='P')
      read.swap+=+(['PG','GP'].includes(vis.category+off.category))
      firstLate??={t,d:d+1,from:off.category,to:vis.category}
    }
  }})
  assert.equal(data.birth,birth)
  assert.equal(first===null,priorMemory)
  return {id,phase,birth,revision,bodyGap,first,read,firstLate,paidE,
    hits:liveHits,decisions:track.length,release:data.release,
    picked:track.filter(x=>x[1]==='P').length,scored:track.filter(x=>x[1]==='P'&&x[3]==='评分').length,
    direct:stats.changed,visible:stats.decisions,steps:measures.length}
}
T.run(__filename,ids,shadow,rows=>{
  const ref=new Map(['old','new'].flatMap(phase=>T.jsonl('results/'+phase+'.jsonl').filter(x=>x.arm==='live').map(x=>[x.id,x])))
  for(const a of rows){
    const v=ref.get(a.id)
    const sum=k=>v.windows.reduce((n,z)=>n+z[k],0)
    assert.equal(a.hits,sum('eaten'));assert.equal(a.decisions,sum('n'));assert.equal(a.picked,sum('pick'))
    assert.equal(a.scored,sum('intent'));assert.equal(a.steps,350)
    assert.equal(a.release,v.release)
    assert.equal(a.direct,v.direct.changed);assert.equal(a.visible,v.direct.n)
    assert(a.bodyGap>=0&&Number.isFinite(a.bodyGap))
  }
  T.rows('results/shadow.jsonl',rows)
  console.log('Original 38 verified, shadow cases',rows.length)
})
