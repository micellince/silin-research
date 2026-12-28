'use strict'
const assert=require('node:assert/strict')
const S=require('./world.js'),fs=require('node:fs')
const {create,run,brain,sense,W,H,D,costs}=S
const half=brain()
assert.equal(half.w.length,17)
assert.deepEqual(half.scores,[0,.5,.5])
half.learn(1,true);half.learn(2,false)
assert(half.scores[1]>.5&&half.scores[2]<.5)
const a=create(314),start=a.start
// 人造视野：身后、墙后、墙角、超出视距的信号全都不可见。
a.wall.fill(0);a.kinds.fill(0)
for(const p of [start-1,start+3,start+2+W,start+6,start+2*W])a.kinds[p]=1
a.wall[start+1]=1
const body={p:start,d:0,t:0,ready:new Int32Array(W*H)}
const eye=sense(a,body)
assert(!eye.can)
assert.deepEqual(eye.objects.map(o=>[o.a,o.b]),[[0,2]])
assert.equal(eye.objects[0].seq,'RFF')
body.ready[start+2*W]=10
assert.equal(sense(a,body).objects.length,0)
body.t=10;assert.deepEqual(sense(a,body),eye)
assert(!('good' in eye)&&!('p' in eye)&&!('ready' in eye))
for(let seed=240001;seed<=240030;seed++){
  const w=create(seed)
  const free=new Set([w.start])
  for(const p of free)for(const d of D)if(!w.wall[p+d])free.add(p+d)
  assert.equal(free.size+w.wall.reduce((a,b)=>a+b,0),W*H)
  for(const q of w.sites)assert(free.has(q))
  for(const mode of S.modes){
    const r=run(w,mode,{trace:true}),z=run(create(seed),mode)
    assert.deepEqual({...r,frames:null},z)
    assert.equal(r.frames.length,r.life+1)
    assert.equal(r.frames.filter(f=>f.event>0).length,r.good)
    assert.equal(r.frames.filter(f=>f.event!==0).length,r.count)
    assert.equal(r.frames.filter(f=>f.event>0)[0]?.t||0,r.first)
    assert.equal(r.E>0,!!r.alive)
    assert(r.life>=S.START && r.life<=S.MAX)
    const seen=new Map()
    for(let j=0;j<r.life;j++){
      const f=r.frames[j],g=r.frames[j+1],act=f.act.action
      assert(f.E>0&&f.E<=100&&!w.wall[f.p])
      assert.equal(g.p,f.p+(act==='F'?D[f.d]:0))
      const target=w.kinds[g.p]
      const hit=act==='F'&&target&&f.active.includes(g.p)
      const good=hit&&target===w.good
      assert.equal(g.event,hit?(good?target:-target):0)
      if(g.event){
        if(seen.has(g.p))assert(j>=seen.get(g.p)+S.WAIT)
        seen.set(g.p,g.t)
      }
      const balance=Math.max(0,Math.min(100,f.E-costs[act]+(good?S.GAIN:0)))
      assert(Math.abs(g.E-balance)<1e-9)
      for(const v of f.eye.visible){
        const q=f.p+D[f.d]*v.a+D[(f.d+1)%4]*v.b
        assert(f.eye.visible.length>0&&q>=0&&q<W*H&&Math.abs(q%W-f.p%W)<=S.RANGE)
      }
      if(f.act.plan){
        assert(f.eye.objects.includes(f.act.plan))
        assert.equal(f.act.plan.seq[0],act)
      }
      if(mode==='wander')assert(!f.act.plan)
      if(!hit)assert.deepEqual(f.scores,g.scores)
    }
  }
  const updated=run(w,'need',{flip:300,trace:true}),fixed=run(w,'need',{flip:300,freeze:300,trace:true})
  assert.deepEqual(updated.frames.slice(0,301),fixed.frames.slice(0,301))
  if(fixed.onset)assert.deepEqual(fixed.onset.scores,fixed.scores)
}
const summary=JSON.parse(fs.readFileSync('results/summary.json','utf8'))
for(const [name,n] of [['runs',512*6*3],['probes',2048],['change',summary.change.n]]){
 const lines=fs.readFileSync('results/'+name+'.csv','utf8').trim().split('\n')
 assert.equal(lines.length,n+1)
 assert(!lines.some(l=>/NaN|undefined/.test(l)))
}
const list=fs.readFileSync('results/runs.csv','utf8').trim().split('\n').slice(1).map(l=>l.split(','))
for(const k of [6,9,12])for(const m of S.modes){
 const rows=list.filter(r=>+r[0]===k&&r[2]===m),g=summary.densities[k][m]
 assert.equal(new Set(rows.map(r=>r[1])).size,512)
 assert.equal(g.survivors,rows.reduce((a,r)=>a+(+r[5]),0))
 assert(Math.abs(rows.reduce((a,r)=>a+(+r[4]),0)/512-g.mean)<.0001)
}
console.log('OK · 17 parameters, occlusion, respawn, energy, blind inputs, all 6 modes × 30 map replays, freeze pairing, CSV totals')

// 事后选择的真实分岔帧。保持局部观测、预测权重和时刻随机数不变。
// 能量只替换一次，测试的是当下的选择，不据此推断两条后续命运。
const demo=create(240001)
const learning=run(demo,'need',{trace:true,flip:300})
const locked=run(demo,'need',{trace:true,flip:300,freeze:300})
const f=learning.frames[348],g=locked.frames[348]
assert.deepEqual(f.eye,g.eye);assert.equal(f.E,g.E);assert.equal(f.d,g.d);assert.equal(f.p,g.p)
assert.equal(f.act.action,'F');assert.equal(g.act.action,'R')
assert.equal(learning.life,1000);assert.equal(locked.life,366)
const price=f.act.plan.cost
for(const E of [46,47]){
  const choice=S.control(f.eye,E,f.scores,'need',demo.seed,348)
  const net=choice.H*S.GAIN*f.scores[1]-price
  assert.equal(choice.action,E===46?'F':'R')
  console.log('World 240001 / step 348 / energy',E,'net',net.toFixed(5),'action',choice.action)
}
