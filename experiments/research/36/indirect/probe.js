// Silin 36 辅助探针。只用 Node 内置库。不会调用或修改主试验控制器。
'use strict'
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const W = require('../base/original24.js')
const M = require('../base/network.js')
const env = require('../base/world.js')
const fixed = Float64Array.from(require('../base/results/weights.json'))
const onlyEnergy = process.argv.includes('--energy')
const K = onlyEnergy ? 2 : M.H + 1, N = 32, PANELS = 128, SWITCH = 128, END = 384
const TIMES = [0,8,32,128,160,256,384]
assert.equal(fixed.length,10693)
assert.equal(M.H,32)

// 训练与检验的地图编号各自单调增长，拒绝前格有墙或物体的初始布局。
const streams = {train:36101000, test:36901000}
function newSeed(key) {
  for (;;) {
    const seed = streams[key]++
    const {w,b} = env.create(seed), p = b.p + W.D[b.d]
    if (!w.wall[p] && !w.kinds[p]) return seed
  }
}
function project(s, landmark) {
  const {w,b} = s
  return env.observe(s).cells.map(c => {
    const p = b.p + W.D[b.d]*c.a + W.D[(b.d+1)%4]*c.b
    return [c.a,c.b,+(c.kind !== 0 || p === landmark?.position)]
  })
}
function occupied(view) {
  return view.find(c => c[0] === 1 && c[1] === 0)[2]
}
function before(seed,endEnergy,pressure) {
  const s = env.create(seed)
  s.b.t = 999
  s.b.E = endEnergy + W.costs.S
  s.b.P = pressure
  assert.equal(occupied(project(s)),0)
  const f = env.observe(s), o = f.options.find(a => a.seq === 'S')
  // 事后补的两项基线。严格取动作前的传感器，除数沿用原编码方式。
  if (onlyEnergy) return {s,o,x: Float64Array.of(f.E/25,1)}
  const z = new Float64Array(M.H), y = new Float64Array(M.O)
  M.forward(fixed,M.sparse(M.encode(f,o)),z,y)
  return {s,o,x: Float64Array.from([...z,1])}
}
function after({s,o},flipped) {
  // 消耗由 27 号世界真正结算。隐藏规则只在动作后生效。
  env.step(s,o)
  const {w,b} = s
  assert.equal(b.t,1000)
  const far = w.wall.findIndex((wall,p) => !wall && !w.kinds[p] &&
    (p%W.W-b.p%W.W)**2+(Math.floor(p/W.W)-Math.floor(b.p/W.W))**2 > W.RANGE**2)
  assert(far >= 0)
  const near = (b.E >= 50) !== flipped
  const position = near ? b.p + W.D[b.d] : far
  const child = {kind:'child',position}
  const view = project(s,child)
  // 相同位置出现一件无关物品，摄像通道没有身份信号。
  const mirror = project(s,{kind:'inert',position})
  assert.deepEqual(view,mirror)
  const seen = occupied(view)
  assert.equal(seen,+near)
  return seen
}

// 递推岭回归，目标中心为 0.5。每个可见的末帧产生一次训练信号。
// 跨代携带学习状态是特设的实验条件，不等价于遗传学。
function birth(parent) {
  const w = parent ? parent.w.slice() : new Float64Array(K)
  const P = parent ? parent.P.slice() : new Float64Array(K*K)
  if (!parent) for (let j=0; j<K; j++) P[j*K+j] = 1
  return {w,P}
}
function raw({w},x) {
  let p = .5
  for (let i=0;i<K;i++) p += w[i]*x[i]
  return p
}
const predict = (r,x) => Math.max(0,Math.min(1,raw(r,x)))
function update(r,x,observation) {
  if (observation == null) return
  const {w,P} = r
  const delta = observation - raw(r,x), v = new Float64Array(K)
  let scale = 1
  for (let i=0;i<K;i++) {
    for (let j=0;j<K;j++) v[i] += P[i*K+j]*x[j]
    scale += x[i]*v[i]
  }
  for (let i=0;i<K;i++) {
    w[i] += delta*v[i]/scale
    for (let j=0;j<K;j++) P[i*K+j] -= v[i]*v[j]/scale
  }
}
function evaluate(panel,population,flipped) {
  let right = 0, pairs = 0, ordered = 0, brier = 0, gap = 0
  for (const r of population) for (const pair of panel) {
    let [empty,full] = pair.map(x => predict(r,x))
    if (flipped) [empty,full] = [full,empty]
    right += +(empty < .5) + +(full >= .5)
    pairs += +(empty < .5 && full >= .5)
    ordered += +(full > empty)
    brier += empty**2 + (1-full)**2
    gap += full-empty
  }
  const m = panel.length*population.length
  return {n:2*m,right,pairs,ordered,accuracy:right/(2*m),both:pairs/m,
    order:ordered/m,brier:brier/(2*m),gap:gap/m}
}
function main() {
  const panel = []
  for (let i=0;i<PANELS;i++) {
    const seed = newSeed('test'), margin = 1+39*W.roll(36990017,i,11)
    const pressure = W.roll(36990017,i,12)*100
    const pair = []
    for (const sign of [-1,1]) {
      const make = () => before(seed,50+sign*margin,pressure)
      const a = make(), b = make()
      assert.deepEqual(a.x,b.x)
      assert.equal(after(a,false),+(sign === 1))
      assert.equal(after(b,true),+(sign === -1))
      pair.push(a.x)
    }
    panel.push(pair)
  }
  const samples = () => Array.from({length:N},()=>birth())
  const groups = {visible:samples(),masked:samples(),permuted:samples()}
  const records = []
  let seen = 0
  function score(g) {
    for (const [name,series] of Object.entries(groups)) {
      const normal = evaluate(panel,series,false), reversed = evaluate(panel,series,true)
      assert.equal(normal.right+reversed.right,normal.n)
      assert(Number.isFinite(normal.brier) && Number.isFinite(reversed.brier))
      records.push({g,name,normal,reversed})
    }
  }
  score(0)
  for (let g=1; g<=END; g++) {
    const rows = []
    for (let i=0;i<N;i++) {
      const seed = newSeed('train')
      const t = (g-1)*N+i
      const sample = before(seed,10+80*W.roll(36100011,t,41),100*W.roll(36100011,t,42))
      const obs = after(sample,g>SWITCH)
      seen += obs
      rows.push({x:sample.x,obs})
    }
    const shift = 1+Math.floor(W.roll(36100013,g,81)*(N-1))
    for (let i=0;i<N;i++) {
      const {x,obs} = rows[i]
      update(groups.visible[i],x,obs)
      update(groups.masked[i],x,null)
      update(groups.permuted[i],x,rows[(i+shift)%N].obs)
      for (const name of Object.keys(groups)) groups[name][i] = birth(groups[name][i])
    }
    if (TIMES.includes(g)) score(g)
  }
  assert(streams.train < 36901000)
  const report = {chains:N,pairedMaps:PANELS,trainSteps:END,switchAfter:SWITCH,
    trainingFrames:N*END,occupiedFrames:seen,mirrorMatches:N*END+4*PANELS,
    records}
  const text = JSON.stringify(report,null,2)+'\n'
  const file = path.join(__dirname,onlyEnergy ? 'energy-only.json' : 'results.json')
  if (process.argv.includes('--check')) assert.equal(text,fs.readFileSync(file,'utf8'))
  else fs.writeFileSync(file,text)
  console.table(records.map(({g,name,normal,reversed})=>({
    g,name,normal:normal.accuracy,reversed:reversed.accuracy,
    pair:(g<=SWITCH?normal:reversed).both,brier:(g<=SWITCH?normal:reversed).brier
  })))
}
main()
