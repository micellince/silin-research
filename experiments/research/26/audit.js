// 看到默认组出现 56 次致死亏损后，回查当时能否选择普通食物。分析不改控制器。
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const L=require('./lab.js')
const folder=path.resolve(process.argv[2]||path.join(__dirname,'results'))
const rows=[]
for(let seed=250001;seed<=250512;seed++){
  const w=L.make(seed),{frames,row}=L.life(w,L.settings.main,'base',true)
  if(!row.fatal)continue
  const before=frames.at(-2),after=frames.at(-1),loss=after.last
  assert.equal(after.t,loss.t)
  assert.equal(loss.fatal,1)
  const candidates=before.eye.objects.filter(o=>o.kind===w.good&&o.seq&&o.cost<before.E)
  const cheapest=candidates.sort((a,b)=>a.cost-b.cost)[0]
  rows.push({seed,step:loss.t,chosen:+loss.aims,E:before.E,arrival:loss.before,
    purpleValue:before.values[3],foodValue:before.values[w.good],
    alternatives:candidates.length,cheapestPath:cheapest?.seq||'',cheapestCost:cheapest?.cost??null,
    priorWins:before.wins,priorLosses:before.losses})
}
const chosen=rows.filter(r=>r.chosen)
const result={total:rows.length,chosen:chosen.length,withFood:chosen.filter(r=>r.alternatives).length,rows}
assert.equal(result.total,require(path.join(folder,'summary.json')).life['base/main'].fatal)
const e=rows.find(r=>r.seed===250017)
assert.equal(e.step,711)
assert.equal(e.cheapestPath,'RF')
assert.equal(e.priorWins,11)
assert.equal(e.priorLosses,3)
assert.equal(rows.find(r=>r.seed===250014).alternatives,0)
fs.writeFileSync(path.join(folder,'fatal.json'),JSON.stringify(result,(k,v)=>typeof v==='number'?+v.toFixed(6):v,2)+'\n')
console.log('Lethal losses / targeted / targeted with a reachable alternative',result.total,result.chosen,result.withFood)
