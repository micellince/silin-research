'use strict'
// 使用原封不动的 38 号世界，而不是复用 39 的观察钩子。
// 只在 get/choose 之前去掉身体收到的点；运动预测头和幼崽眼睛始终看见原场景。
const assert=require('node:assert/strict')
const S=require('./world38'),T=require('./pool'),R=require('./base/run'),V=require('./base/world')
const nominal=T.jsonl('results/repeat.jsonl')
const cases=nominal.filter(x=>x.first||x.id%127===0||x.id===26713)
const check=(r,early)=>{
  let age=null
  const a={both:0,bp:0,bg:0,pick:0,intent:0,eaten:0,food:0,sleep:0,dist:0,n:0}
  const ops=[],route=Array(351).fill(''),moves=[],contacts=[]
  const {data}=S.run(r.id,'t45m24',{probe:({t,w,data:m,parent:p,child:c,pr})=>{
    if(!c||t>m.birth+350)return
    const d=t-m.birth
    if(!early||d>=45)p.sight.point=null
    if(d===0)age=t
    moves.push(pr.act)
    if(d>0&&pr.hit===3)contacts.push([d,p.b.p,pr.dose])
    if(d>45){
      a.eaten+=+(pr.hit===3);a.food+=+(pr.hit===w.good);a.dist+=+pr.moved;a.sleep+=+(pr.act==='Z')
    }
    if(d>=350||p.plan||p.b.E===0)return
    const b=p.b
    const f=V.fromEye(p.sight,b.E,b.P,b.t,p.m)
    f.pointBits=p.eye.bits
    const scores=R.predict(f,p.net)
    const hit=R.choose(f,scores,p.motion,p.n)
    const cat=o=>o.kind===w.good?'G':o.kind===3?'P':o.kind?'B':o.seq
    const o=f.options[hit.chosen],k=cat(o)
    route[d+1]=o.seq
    const types=f.options.map(cat),dual=types.includes('P')&&types.includes('G')
    ops[d+1]={k,why:hit.reason,top:cat(f.options[R.best(scores)]),dual}
    if(d>=45){
      a.n++;a.both+=+dual;a.bp+=+(dual&&k==='P');a.bg+=+(dual&&k==='G')
      a.pick+=+(k==='P');a.intent+=+(k==='P'&&hit.reason==='评分')
    }
  }})
  assert.equal(data.birth,r.birth)
  assert.equal(age,r.birth)
  if(r.birth)assert.deepEqual(a,r[early?'early':'hidden'])
  return {route,moves,contacts,ops}
}
const one=r=>{
  const x=check(r,true)
  if(!r.birth)return null
  const y=check(r,false)
  function diff(a,b){const i=a.findIndex((v,j)=>v!==b[j]);return i<0?null:i}
  assert.equal(diff(x.moves,y.moves),r.act)
  assert.equal(diff(x.route,y.route),r.route)
  assert.equal(!!r.first,!!r.route&&r.route>45)
  if(r.id===26713){
    assert.equal(r.route,null);assert.equal(r.act,null)
    assert.equal(x.route[71],'F');assert.equal(y.route[71],'F')
    assert.deepEqual([x.ops[71].k,x.ops[71].top,x.ops[71].why],['P','P','评分'])
    assert.deepEqual([y.ops[71].k,y.ops[71].top,y.ops[71].why],['P','S','无目标游走'])
    assert.deepEqual(x.contacts,y.contacts)
  }
  if(r.first){
    const f=r.first,d=r.route,z=x.ops[d],g=y.ops[d]
    assert.deepEqual([f.to,f.from,f.toWhy,f.fromWhy,f.top,f.otherTop,f.dual],[z.k,g.k,z.why,g.why,z.top,g.top,z.dual])
    const meals=u=>u.contacts.filter(m=>m[0]>=d&&m[0]<d+45)
    assert.deepEqual(f.seenHits,meals(x))
    assert.deepEqual(f.offHits,meals(y))
    assert.equal(f.actNow,r.route===r.act)
  }
  return r.route
}
T.run(__filename,cases,one,answers=>{
  const ids=T.jsonl('results/screen.jsonl').map(r=>r.id).concat(nominal.map(x=>x.id))
  assert.equal(ids.length,43264)
  const seeds=new Set(ids.map(id=>S.asSeed(id).map))
  assert.equal(seeds.size,ids.length)
  const third=require('./results/repeat-summary.json')
  assert.equal(answers.filter(v=>v>45).length,third.late)
  assert.equal(third.birth,nominal.filter(x=>x.birth).length)
  const d=nominal.filter(u=>u.first&&u.early.eaten!==u.hidden.eaten)
  const v=third.laterPurpleCounts
  assert.equal(d.length,v.allLate[0]+v.allLate[2])
  assert.equal(d.filter(u=>u.first.from!=='P'&&u.first.to!=='P').length,v.firstNotPurple[0]+v.firstNotPurple[2])
  assert.equal(d.filter(u=>u.first.from==='Z'||u.first.to==='Z').length,v.firstSleep[0]+v.firstSleep[2])
  const f=nominal.filter(x=>x.first).map(x=>x.first)
  assert.equal(third.in,f.filter(x=>x.to==='P'&&x.from!=='P').length)
  assert.equal(third.out,f.filter(x=>x.from==='P'&&x.to!=='P').length)
  const news=require('./results/new-summary.json')
  const rows=T.jsonl('results/new.jsonl')
  for(const key of Object.keys(news.windows['01-350'].arms)){
    const data=rows.filter(x=>x.arm===key)
    for(const label of ['01-45','46-350','01-350']){
      const check=news.windows[label].arms[key]
      const w=data.flatMap(x=>label==='01-45'?x.windows.slice(0,1):label==='46-350'?x.windows.slice(1):x.windows)
      for(const k of ['n','pick','intent','both','bp','bg','bi','known','kp','food','eaten','won','lost','sleep']){
        assert.equal(check.counts[k],w.reduce((s,v)=>s+v[k],0))
      }
      const c=check.counts
      assert(Math.abs(check.averages.dualPurple-100*c.bp/c.both)<1e-7)
      assert(Math.abs(check.averages.withFoodTarget-100*c.bp/(c.bp+c.bg))<1e-7)
    }
  }
  const late=T.jsonl('results/first-forks.jsonl').filter(x=>x.phase==='new'&&x.d>45&&x.arm==='early')
  assert.equal(late.length,37)
  assert.equal(late.filter(x=>x.d===x.choice).length,6)
  const audit={uniqueSeeds:seeds.size,originalWorldChecks:answers.length,allLate:third.late,
    every127:nominal.filter(x=>x.id%127===0).length,confirmedFirstPurple:third.in+third.out,
    verifiedEarlierLate:late.length}
  T.write('results/audit.json',JSON.stringify(audit,null,2)+'\n')
  console.log(audit)
})
