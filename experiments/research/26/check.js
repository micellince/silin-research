'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict'),L=require('./lab.js'),W=require('./original24.js')
const eq=(a,b)=>assert(Math.abs(a-b)<2e-5,a+' ≠ '+b)
const s=JSON.parse(fs.readFileSync('results/summary.json','utf8'))
function table(name){
  const [title,...lines]=fs.readFileSync(name,'utf8').trim().split('\n')
  const cols=title.split(',')
  return lines.map(line=>{
    const fields=line.split(',')
    assert.equal(fields.length,cols.length)
    return Object.fromEntries(cols.map((c,i)=>{
      const x=fields[i]
      if(['id','supply','readout'].includes(c))return [c,x]
      assert(x.length&&Number.isFinite(+x))
      return [c,+x]
    }))
  })
}
const rows=table('results/life.csv'),probes=table('results/probe.csv')
assert.equal(rows.length,512*12*3)
assert.equal(probes.length,512*10*4)
const index=new Map(rows.map(r=>[[r.seed,r.supply,r.id].join('/'),r]))
assert.equal(index.size,rows.length)
for(const x of rows){
  eq(x.end,W.START+x.extra-x.spent+x.floor+x.foodStored+x.stored)
  eq(x.raw,x.wins*x.win-x.losses*x.loss)
  assert(x.directed<=x.touch&&x.aim<=x.visible&&x.both<=x.visible&&x.choosePurple+x.chooseFood<=x.both)
  assert(x.fatal<=1-x.alive&&x.firstFatal<=x.fatal)
  assert(x.end>=0&&x.end<=100&&x.touch===x.wins+x.losses)
  if(x.supply==='full'){assert.equal(x.aim,0);assert.equal(x.alive,1)}
  if(x.id.startsWith('fixed'))assert.equal(x.losses,0)
  const ref=index.get([x.seed,x.supply,'old'].join('/'))
  assert.equal(x.first,ref.first)
  if(x.id==='rise'){
    const h=index.get([x.seed,x.supply,'half'].join('/'))
    assert.equal(x.alive530,h.alive530)
    assert.equal(x.touch-x.lateTouch,h.touch-h.lateTouch)
  }
}
for(const p of probes)assert([0,.5,1].includes(p.purple)&&[0,1].includes(p.food+p.purple))
for(const [k,v] of Object.entries(s.life)){
  const g=rows.filter(x=>k===x.supply+'/'+x.id)
  assert.equal(g.length,512)
  for(const m of ['alive','touch','directed','aim','both','fatal','choosePurple','visible','raw','stored','overflow']){
    eq(v[m],g.reduce((a,b)=>a+b[m],0))
  }
  eq(v.aimRate,v.aim/v.visible)
}
assert.equal(L.probability(L.settings.rise,529),.5)
assert.equal(L.probability(L.settings.rise,530),.9)
eq(L.mean(L.settings.main),27.2)
eq(L.mean(L.settings.half),12)
eq(L.mean(L.settings.big26),26)
eq(L.compare(L.settings.main,60).stored,20.2)
eq(L.compare(L.settings.main,26).fatal,.3)
eq(L.compare(L.settings.main,26.01).fatal,0)
eq(L.compare(L.settings.main,100-33.8/.7).stored,26)
assert.throws(()=>L.odds(1,1,1.2))
for(let seed=250001;seed<250025;seed++){
  const w=L.make(seed)
  const old=L.life(w,L.settings.old,'base',true)
  for(const cfg of [L.settings.main,L.settings.rise,L.settings.fall,L.odds(50,50,0),L.odds(50,26,1)]){
    const {frames,row}=L.life(w,cfg,'base',true)
    assert.deepEqual(old.frames.slice(0,61),frames.slice(0,61))
    assert.equal(frames.length,row.life+1)
    for(const f of frames){
      if(f.t<60)assert(f.eye.objects.every(o=>o.kind!==3))
      if(f.act?.plan)assert(f.eye.objects.includes(f.act.plan))
      if(f.last?.t===f.t){
        const q=f.last
        assert.equal(q.delta,L.amount(seed,f.t-1,f.p,cfg))
        eq(q.after-q.before,q.stored)
        if(cfg.p===0)assert(q.delta<0)
        if(cfg.p===1)assert(q.delta>0)
      }
    }
  }
}
const ex=L.life(L.make(250014),L.settings.main,'base',true)
assert.deepEqual(ex.frames.filter(f=>f.last?.t===f.t).map(f=>f.last.delta),[50,50,-26,-26,-26])
assert.equal(ex.row.fatal,1)
assert.equal(ex.row.life,207)
eq(ex.frames.at(-1).last.before,24.36)
const oldFile='../25/results/life.csv'
if(fs.existsSync(oldFile)){
 const old=table(oldFile).filter(r=>r.readout==='net'&&r.A===2)
 assert.equal(old.length,1536)
 for(const a of old){
   const b=index.get([a.seed,a.supply,'old'].join('/'))
   for(const k of ['life','alive','end','touch','aim','visible','directed','first','wins','losses','raw','hitFood','estimate','spent','extra'])eq(a[k],b[k])
 }
 console.log('25 regression: 1536 matched records, 15 fields')
}
assert.deepEqual([s.life['base/old'].alive,s.life['base/old'].aim,s.life['base/old'].visible],[228,5202,94324])
console.log('OK: 18,432 lives, 20,480 fork records, balance, switching, pre-contact equivalence and replay')
