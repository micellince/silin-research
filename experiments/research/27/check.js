'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),env=require('./world.js')
const M=require('./network.js'),W=require('./original24.js'),L=require('./lab26.js')
const {predict,replay,choose,best}=require('./run.js'),train=require('./train.js')
const w=require('./results/weights.json'),data=require('./results/held.json')
const near=(x,y)=>assert(Math.abs(x-y)<1e-6,x+' vs '+y)
const code=(f,i=0,mask)=>M.encode(f,f.options[i],mask)
assert.equal(w.length,M.S);assert(w.every(Number.isFinite))
const x=env.historical()
assert.equal(x.mem[2].n,14);assert.equal(x.mem[2].win,11);assert.equal(x.mem[2].loss,3)
near(x.E,19.44)
const changedE={...x,E:45},changedP={...x,P:90}
const differing=(a,b)=>a.flatMap((z,i)=>z!==b[i]?[i]:[])
assert.deepEqual(differing(code(x),code(changedE)),[0])
assert.deepEqual(differing(code(x),code(changedP)),[1])
assert.deepEqual(code(x,0,'energy'),code(changedE,0,'energy'))
assert.deepEqual(code(x,0,'pressure'),code(changedP,0,'pressure'))
assert.notDeepEqual(predict(x),predict(changedE));assert.notDeepEqual(predict(x),predict(changedP))
assert.deepEqual(predict(x),predict({...x,chosen:1,seed:1234,ticksLeft:1,good:1,absolutePosition:367,trueChance:1,forecast:0}))
const missing=structuredClone(x)
missing.cells.splice(missing.cells.findIndex(c=>!c.kind),1)
assert.notDeepEqual(code(x),code(missing))
const noContact=env.memory(),zero=env.memory()
zero.record(1,'F',1,0,-1)
const eye={visible:[],objects:[],can:false}
assert.notDeepEqual(code(env.fromEye(eye,30,30,1,noContact)),code(env.fromEye(eye,30,30,1,zero)))
const s1=env.memory(),s2=env.memory()
for(const m of [s1,s2])m.record(1,'F',1,26,25)
s2.record(2,'F',1,26,25)
for(const m of [s1,s2]){
 m.record(3,'Z',0,0,-2.4);m.record(4,'F',1,26,25)
}
const f1=env.fromEye(eye,30,30,4,s1),f2=env.fromEye(eye,30,30,4,s2)
assert.equal(f1.mem[0].mean,f2.mem[0].mean);assert.notDeepEqual(code(f1),code(f2))
const lab=env.create(272001)
lab.b.E=70;lab.b.P=65
lab.m.record(0,'F',2,26,25)
const pause=env.observe(lab).options.find(o=>o.seq==='S')
const nap=env.observe(lab).options.find(o=>o.seq==='Z')
const a=env.step(lab,pause)
assert(a.pressure>65&&a.queue===1)
const b=env.step(lab,nap)
near(b.pressure,a.pressure-26);assert.equal(b.queue,0)
assert.equal(lab.m.get(lab.b.t).mem[1].n,1)
lab.b.E=.1
assert.equal(env.step(lab,pause).empty,1);assert.equal(env.recover(lab),true);assert.equal(lab.b.E,8)
assert(env.observe(lab).P>0)
let blocked=0
for(let seed=272001;seed<=272048;seed++){
  const ctx=env.create(seed)
  ctx.b.t=79
  const f=env.observe(ctx),p=predict(f),choice=choose(f,p,99,0)
  const unseen=ctx.w.sites.filter(q=>!W.geometry(ctx.w,ctx.b.p,ctx.b.d).contacts.some(c=>c.q===q))
  assert(unseen.length)
  for(const q of unseen){ctx.w.kinds[q]=3;ctx.b.ready[q]=900}
  ctx.w.seed+=99;ctx.w.good=3-ctx.w.good;ctx.w.cache=[]
  const g=env.observe(ctx)
  assert.deepEqual(f,g);assert.deepEqual(p,predict(g));assert.deepEqual(choice,choose(g,predict(g),99,0))
  for(const k of ['p','d','wall','good','ready','seed','limit','chosen','outcome','active'])assert(!(k in g))
  for(const r of replay(seed,40)){
    const {f,actual}=r
    for(const o of f.options)assert(M.encode(f,o).every(Number.isFinite))
    for(const c of f.cells){
      if(c.kind>0&&!f.options.some(o=>o.a===c.a&&o.b===c.b)){
        blocked++;const u=structuredClone(f)
        u.cells.find(q=>q.a===c.a&&q.b===c.b).kind=0
        assert.notDeepEqual(code(f),code(u))
      }
    }
    assert(actual.energy>=0&&actual.energy<=100&&actual.pressure>=0&&actual.pressure<=100)
    if(f.options[f.chosen].seq==='Z')assert.equal(actual.queue,0)
  }
}
assert(blocked>0)
// 同一局部状态，接触后才结算。改变未来胜率不应改变接触前的输入。
const fixtures=[env.create(272099),env.create(272099)]
for(const c of fixtures){
  c.b.t=530
  const q=c.w.purple.find(q=>W.D.some(d=>!c.w.wall[q-d]))
  c.b.d=W.D.findIndex(d=>!c.w.wall[q-d]);c.b.p=q-W.D[c.b.d]
}
const shown=fixtures.map(env.observe)
assert.deepEqual(shown[0],shown[1]);assert.deepEqual(...shown.map(f=>predict(f)))
const outcomes=fixtures.map((f,i)=>env.step(f,shown[i].options.find(o=>o.seq==='F'),L.odds(50,26,.7,i)))
assert.deepEqual(outcomes.map(q=>q.energy),[45,100])
// 困意独立变化时，旧世界 711 这个动作的体力结算不变。
const oldCtx=env.create(250017),before=L.life(oldCtx.w,L.settings.main,'base',true).frames[710]
for(const P of [30,90]){
  const c=env.create(250017)
  Object.assign(c.b,{E:before.E,p:before.p,d:before.d,t:710,P})
  const o=env.observe(c).options.find(o=>o.seq==='F')
  assert.equal(o.kind,3)
  assert.equal(env.step(c,o).energy,0)
}
const held=train.dataset(271001,data.TEST)
near(train.stats(held,w,'none').energy,data.models.none.all.energy)
const events=held.filter(r=>r.o.kind===3)
const avg=v=>v.reduce((a,b)=>a+b,0)/v.length
const probes=[19.44,45].map(E=>{
  const pair=events.map(({f,o})=>[30,90].map(P=>M.predict(w,{...f,E,P},o)))
  return {E,n:pair.length,P30:avg(pair.map(q=>q[0].empty)),P90:avg(pair.map(q=>q[1].empty)),
   meanAbsChange:avg(pair.map(q=>Math.abs(q[1].empty-q[0].empty)))}
})
fs.writeFileSync('results/sensitivity.json',JSON.stringify(probes,null,2)+'\n')
console.log('Passed: 48 map changes, 1920 decision frames,',blocked,'visible targets without routes, observed vs unknown, E/P isolation, sleep consolidation, reversible exhaustion.')
console.log(probes)
