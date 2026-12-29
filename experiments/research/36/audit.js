// 独立复验，不写入实验结果。例：node audit.js 0 1 4
// 留下 0、1、4 是为了同时覆盖耗尽、两条门槛下不同的断代、完整传递。
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const hash=require('node:crypto').createHash
const C=require('./core'),V=require('./base/world'),W=require('./base/original24')
const M=require('./base/network'),R=require('./base/run'),L=require('./base/lab26')
const original=require('./base/results/weights.json')
const ids=process.argv.length>2?process.argv.slice(2).map(Number):[0,1,4]
const log={ids,sourceFiles:0,distinctSeeds:0,oneChildLifeRuns:0,commonLifeReplays:0,matchingTicks:0,matchingDecisions:0,frozenExams:0,gates:[]}

// 原始文件的散列取自 ../27。离线包不需要旧目录。
const files={
  'network.js':'ce99f133eefc5e252d55d702fe85667e6a9d6b7991fd374e9343c32312ce853e',
  'run.js':'b39027f2aea3a9e03d6845bdaa01ed78760d6300818384ad54cbf9802b92f4b8',
  'world.js':'5e867bf566c08314b6809357eff3f1abb0185c50ab7fee8984e170815700ba0f',
  'original24.js':'b2a0fdfdc7a4343fe83396124a82bb97da050d6edaab7e67948a745db2d31d99',
  'lab26.js':'4c483777b4e84fa05bc7f54e9da2db4a9d8722bc6d3403716bf0476050806b52',
  'results/weights.json':'b51ceadf7ab1536cf1440e7739f7419a1d24958f308725c2ed44a28917ec573d'
}
for(const [file,sum] of Object.entries(files)){
  assert.equal(hash('sha256').update(fs.readFileSync(path.join(__dirname,'base',file))).digest('hex'),sum,file)
  log.sourceFiles++
}
assert.deepEqual([M.I,M.H,M.O,M.S,M.B,original.length,C.T,C.delta,C.A0],[328,32,5,10693,10528,10693,1000,.002,72])
assert.deepEqual([...C.model(C.base())],original)
assert.deepEqual(C.base(),original.slice(10528,10560))

// 只在本进程内包装第 27 轮选择器，记录全部预测及落选动作。返回原决策对象。
// 保留完整轨迹以逐一比较，避免只检查批处理的 sig 或仅比较末帧。
const life=C.life,choose=R.choose
let decisions,captured
R.choose=function(f,ps,seed,i){
  const a=choose(f,ps,seed,i)
  if(decisions)decisions.push([i,f.t,f.E,f.P,ps,a.chosen,a.reason])
  return a
}
C.life=function(s,row,opts){
  const start={s:{...s},e:opts.e,row:row.slice()}
  decisions=[]
  const {out,row:final}=life(s,row,{...opts,trace:true})
  const {trace,...summary}=out
  captured.push({start,final,frames:trace.frames,decisions})
  decisions=null
  return {out:summary,row:final}
}
// 先包装，再加载 family，确保真实的 family() 接到探针。
const F=require('./family'),{read}=require('./batch')
assert.deepEqual([F.N,F.G],[512,16])
assert.deepEqual(F.groups,{train:{},drift:{learn:false},reset:{reset:true},fixed:{noEnergy:true},clone:{scale:0},steep:{end:4}})
const unique=new Set()
for(let id=0;id<F.N;id++)for(const exam of [false,true])for(let g=0;g<(exam?4:17);g++){
  const s=C.seeds(id,g,exam)
  for(const value of [s.map,s.motion,s.birth]){
    assert(Number.isInteger(value)&&!unique.has(value))
    unique.add(value)
  }
}
log.distinctSeeds=unique.size
for(const gate of [0,26,52]){
  assert(F.allowed(gate,gate))
  assert(!F.allowed(gate-1e-8,gate))
}

// 绕过控制器，从终点前几拍强制触发跨界的睡眠、转向和恢复。
for(const left of [1,2,3,4,5,6]){
  const ctx=C.fresh(1,60)
  ctx.b.t=1000-left;ctx.b.P=70
  ctx.m.record(1,'F',1,26,25)
  const r=C.step(ctx,{seq:'Z',duration:6},1.25,L.settings.main)
  let e=60
  for(let t=1000-left;t<1000;t++)e-=.4*(.25+(t/1000)**3)
  assert.deepEqual([ctx.b.t,ctx.b.E,ctx.b.P,ctx.m.queue(),r.short],[1000,e,left===6?44:70,+(left<6),left<6])
  const c=C.fresh(2,0)
  c.b.t=1000-left;C.recover(c)
  assert.deepEqual([c.b.t,c.b.E],[Math.min(1000,1004-left),left<4?0:8])
}
const end=C.fresh(4,60)
end.b.t=999
assert(C.step(end,{seq:'LLL',duration:3},4,L.settings.main).short)
assert.equal(end.b.t,1000)
assert.equal(end.b.E,60-.64*(.25+3.75*.999**3))
const fresh=V.observe(C.fresh(3,0))
assert.deepEqual([fresh.E,fresh.P,fresh.t,fresh.queue,fresh.previous],[0,0,0,0,null])
assert(fresh.mem.every(x=>x.n===0))

function verifyBirth(id,group,g,previousE,previousRow,actualE,actualRow){
  const e=g===0||group==='fixed'?72:previousE
  const prior=g===0||group==='reset'?C.base():previousRow
  const scale=g===0||group==='clone'?0:.002
  const seed=C.seeds(id,g).birth
  const target=prior.map((v,j)=>v+scale*(2*W.roll(seed,j,135)-1))
  assert.equal(actualE,e);assert.deepEqual(actualRow,target)
  assert(target.every((v,j)=>Math.abs(v-prior[j])<=.002+1e-15))
  if(scale)assert.notDeepEqual(target,prior)
  const model=C.model(actualRow)
  assert.deepEqual([...model.slice(0,M.B)],original.slice(0,M.B))
  assert.deepEqual([...model.slice(M.B+M.H)],original.slice(M.B+M.H))
}
for(const id of ids){
  assert(Number.isInteger(id)&&id>=0&&id<F.N)
  const disk=read(id)
  assert.equal(disk.id,id)
  for(const group of Object.keys(F.groups)){
    captured=[]
    const d=F.family(id,group,0), parents=captured
    assert.deepEqual(d,disk.lines[group])
    assert.equal(parents.length,F.G)
    for(let g=0;g<=F.G;g++){
      const p=parents[g],b=p?p.start:d.baby
      verifyBirth(id,group,g,d.history[g-1]?.e,parents[g-1]?.final,b.e,b.row)
      if(!p)break
      const rec=d.history[g]
      assert.deepEqual(p.start.s,C.seeds(id,g))
      assert.equal(p.frames.length,1001)
      assert.deepEqual(p.frames[0].slice(2),[+b.e.toFixed(3),0,'-',0,0])
      assert.equal(p.frames.at(-1)[2],+rec.e.toFixed(3))
      assert.equal(p.decisions.length,rec.n)
      if(!b.e)assert.deepEqual(p.frames.slice(1,5).map(x=>x[2]),[0,0,0,8])
      if(group==='drift'){assert.equal(rec.updates,0);assert.deepEqual(p.final,b.row)}
      else{assert(rec.updates>=rec.n-1&&rec.updates<=rec.n);assert.notDeepEqual(p.final,b.row)}
      log.oneChildLifeRuns++
    }
    if(group!=='train')continue
    for(const gate of [26,52]){
      captured=[]
      const gated=F.family(id,group,gate)
      const cut=d.history.findIndex(x=>x.e<gate)
      const n=cut===-1?F.G:cut+1
      assert.equal(captured.length,n)
      assert.deepEqual(gated.history,d.history.slice(0,n))
      assert.deepEqual(gated.baby,cut===-1?d.baby:null)
      for(let i=0;i<n;i++){
        assert.deepEqual(captured[i],parents[i])
        log.commonLifeReplays++;log.matchingTicks+=1000
        log.matchingDecisions+=parents[i].decisions.length
      }
      log.gates.push({id,gate,births:cut===-1?F.G:cut})
    }
  }
  // 冻结后在原图以外的四张图独立重放。重建生物初始条件和胜率。
  assert.equal(disk.tests.length,4)
  for(let k=0;k<4;k++)for(const [name,record] of Object.entries(disk.tests[k])){
    const row=name==='ancestor'?C.base():disk.lines[name].baby.row
    const {out,row:final}=life(C.seeds(id,k,true),row,{e:72,learn:false,odds:L.odds(50,26,k<2?.7:.3)})
    const {different,seen,probe,...summary}=record
    assert.deepEqual(out,summary);assert.deepEqual(row,final)
    log.frozenExams++
  }
}
console.log(JSON.stringify({ok:true,...log},null,2))
