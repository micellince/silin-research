// 第 25 轮 · 只改变补能时机或信号密度，不改变第 24 轮的策略。
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const crypto = require('node:crypto')
const sha = crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname, 'original24.js'))).digest('hex')
assert.equal(sha, 'b2a0fdfdc7a4343fe83396124a82bb97da050d6edaab7e67948a745db2d31d99')
const W = require('./original24.js')
const K = 512, start = 250001, cut = 60, limit = 1000
assert.equal(limit, W.MAX)

// 按原 run 结算每次接触。外源能量只在下一次决策之前加，不参与 learn。
function simulate(w, mode, refill, key) {
  const b = {p:w.start, d:w.orient, E:W.START, t:0, ready:new Int32Array(W.W*W.H)}
  const net = W.brain(), seen = new Set([b.p]), trace = []
  let roam=0, moves=0, stop=0, contacts=0, positive=0, external=0, foodEnergy=0, cost=0
  const row={seed:w.seed,condition:key}
  function record(suffix) {
    const vars = {ticks:b.t, unique:seen.size, roam, route:b.t-roam, moves,
                  turns:b.t-moves-stop, stop, contacts, positive}
    for (const [k,v] of Object.entries(vars)) row[k+suffix]=v
  }
  while (b.t<limit && b.E>0) {
    if (refill) {external+=100-b.E; b.E=100}
    const eye=W.sense(w,b), act=W.control(eye,b.E,net.scores,mode,w.seed,b.t)
    if (refill) assert.ok(act.H===0 && act.plan===null)
    if (!act.plan) roam++
    const a=act.action
    b.E-=W.costs[a]; cost+=W.costs[a]
    if(a==='S') stop++
    if(a==='L'||a==='R') b.d=(b.d+(a==='L'?3:1))%4
    if(a==='F'&&eye.can) {
      moves++
      b.p+=W.D[b.d]
      seen.add(b.p)
      const k=w.kinds[b.p]
      if(k && b.t>=b.ready[b.p]) {
        contacts++
        b.ready[b.p]=b.t+1+W.WAIT
        const afterCost=b.E
        if(k===w.good) b.E=Math.min(100,b.E+W.GAIN)
        const got=b.E>afterCost+1e-9
        assert.equal(got,k===w.good)
        if(got) positive++
        foodEnergy+=b.E-afterCost
        net.learn(k,got)
      }
    }
    b.t++
    b.E=Math.max(0,b.E)
    trace.push(a+','+b.p+','+b.d)
    if(b.t===cut) {assert.ok(b.E>0);record('60')}
  }
  record('')
  Object.assign(row,{alive:+(b.E>0),E:b.E,external,foodEnergy,cost})
  assert.ok(Math.abs(b.E-Math.max(0,W.START+external+foodEnergy-cost))<1e-7)
  if(refill) assert.equal(foodEnergy,positive)
  if(!refill) {
    // 无外源补充的两组逐步核对原版 run 的动作、位置、朝向，以及终点统计与学习结果。
    const orig=W.run(w,mode,{trace:true,limit})
    assert.equal(orig.life,b.t)
    for(let i=0;i<b.t;i++){
      const f=orig.frames[i], q=orig.frames[i+1]
      assert.equal(trace[i], f.act.action+','+q.p+','+q.d)
    }
    assert.deepEqual([b.E,cost,contacts,positive,net.scores],[orig.E,orig.cost,orig.count,orig.good,orig.scores])
  }
  return {row,trace}
}
const keys=['standard','full','dense','full_wander']
const data=Object.fromEntries(keys.map(key=>[key,[]]))
const rows=[]
let matched=0
for(let seed=start;seed<start+K;seed++) {
  const w=W.create(seed,9), dense=W.create(seed,18)
  for (const key of ['start','orient','good','wall']) assert.deepEqual(w[key],dense[key])
  assert.deepEqual(w.sites,dense.sites.slice(0,18))
  const tests=[simulate(w,'need',false,'standard'),simulate(w,'need',true,'full'),
               simulate(dense,'need',false,'dense'),simulate(w,'wander',true,'full_wander')]
  assert.deepEqual(tests[1].trace,tests[3].trace)
  matched++
  for (const {row} of tests) {
    data[row.condition].push(row)
    rows.push(row)
  }
}
const sum=a=>a.reduce((s,v)=>s+v,0)
const mean=a=>sum(a)/a.length
const stats={}
for(const k of keys) {
  const set=data[k], total=v=>sum(set.map(r=>r[v]))
  stats[k]={alive:total('alive'),minTicks:Math.min(...set.map(r=>r.ticks))}
  const avg={}
  for(const name of Object.keys(set[0]).slice(2)) avg[name]=total(name)/K
  stats[k].mean=avg
  for (const s of ['60','']) {
    for(const v of ['roam','route','moves','stop','turns']) {
      stats[k][v+'Fraction'+s]=total(v+s)/total('ticks'+s)
    }
    stats[k]['meanPerSeedRoamFraction'+s]=mean(set.map(r=>r['roam'+s]/r['ticks'+s]))
  }
}
const paired={}
for (const other of ['full','dense']) {
  const d=data[other].map((r,i)=>r.unique60-data.standard[i].unique60)
  const m=mean(d), se=Math.sqrt(sum(d.map(x=>(x-m)**2))/(K-1)/K)
  paired[other+'MinusStandardUnique60']={mean:m,normal95:[m-1.96*se,m+1.96*se],
    more:d.filter(x=>x>0).length,same:d.filter(x=>x===0).length,fewer:d.filter(x=>x<0).length}
}
const result={sha256:sha,start,end:start+K-1,K,cut,limit,matchedFullWander:matched,stats,paired}
const out=path.join(__dirname,'results')
fs.mkdirSync(out,{recursive:true})
const cols=Object.keys(rows[0])
fs.writeFileSync(path.join(out,'base.csv'),[cols.join(','),...rows.map(r=>cols.map(c=>r[c]).join(','))].join('\n')+'\n')
fs.writeFileSync(path.join(out,'base.json'),JSON.stringify(result,null,2)+'\n')
console.log(JSON.stringify(result,null,2))
