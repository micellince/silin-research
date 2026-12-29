'use strict'
const fs=require('node:fs'),M=require('./network.js'),env=require('./world.js')
const {roll}=require('./original24.js')
const weights=require('./results/weights.json')
const best=ps=>ps.reduce((j,p,i)=>p.score>ps[j].score?i:j,0)
function predict(f,w=weights){return f.options.map(o=>M.predict(w,f,o))}
function choose(f,ps,seed,i){
  const top=best(ps),idle=f.options[top].seq==='S'
  // 延续前代的游走。停留得分最高时不设目标。否则仍保留 8% 自发运动。
  if(!idle&&roll(seed,i,9100)>=.08)return {chosen:top,reason:'评分'}
  const u=roll(seed,i,9101)
  const seq=u<.12?'S':f.can&&u<.72?'F':u<(f.can?.86:.56)?'L':'R'
  const chosen=f.options.findIndex(o=>o.seq===seq)
  if(chosen<0)throw Error('Missing motor choice')
  return {chosen,reason:idle?'无目标游走':'自发运动'}
}
function replay(seed,n){
  const ctx=env.create(seed),rows=[]
  for(let i=0;i<n;i++){
    const f=env.observe(ctx),ps=predict(f),pick=choose(f,ps,seed,i)
    const o=f.options[pick.chosen],actual=env.step(ctx,o)
    const after=env.observe(ctx)
    actual.objects=after.cells.filter(c=>c.kind>0).length
    rows.push({f:{...f,...pick},pred:ps[pick.chosen],actual})
    env.recover(ctx)
  }
  return rows
}
function probe(){
  const f=env.historical()
  // 不更改旧记录。t=710 的旧眼睛和接触历史相同，只有两个读数可变。
  return [5,19.44,45,70].flatMap(E=>[30,90].map(P=>{
    const g={...f,E,P},ps=predict(g)
    return {E,P,preferred:g.options[best(ps)].name,options:ps.map((p,i)=>({action:g.options[i].name,...p}))}
  }))
}
const write=(name,data)=>fs.writeFileSync('results/'+name+'.json',JSON.stringify(data,null,2)+'\n')
function main(){
  const test=require('./train.js'),h=require('./results/held.json')
  const held=test.dataset(271001,h.TEST)
  // 无模型的参照值。身体两项都假设保持原读数。
  function compare(rows){
    const stats={n:rows.length,copyE:0,copyP:0,netE:0,netP:0,queueMAE:0,emptyBrier:0,empty:0}
    for(const {f,pred,actual} of rows){
      stats.copyE+=Math.abs(f.E-actual.energy);stats.copyP+=Math.abs(f.P-actual.pressure)
      stats.netE+=Math.abs(pred.energy-actual.energy);stats.netP+=Math.abs(pred.pressure-actual.pressure)
      stats.empty+=actual.empty;stats.emptyBrier+=(pred.empty-actual.empty)**2
      stats.queueMAE+=Math.abs(pred.queue-actual.queue)
    }
    for(const k of Object.keys(stats))if(!['n','empty'].includes(k))stats[k]/=rows.length
    return stats
  }
  const hrows=held.map(({f,o,y})=>({f,pred:M.predict(weights,f,o),actual:{energy:100*y[0],pressure:100*y[1],queue:10*y[2],empty:y[3]}}))
  const counts={scored:0,wander:0,sleep:0,processed:0,contacts:0}
  const runs=[],slices=[]
  for(let seed=272001;seed<=272048;seed++){
    const rows=replay(seed,180)
    for(const r of rows){
      const {f}=r,o=f.options[f.chosen]
      if(o.seq==='Z'){counts.sleep++;counts.processed+=f.queue}
      if(o.kind)counts.contacts++
      if(f.reason==='评分')counts.scored++;else counts.wander++
    }
    runs.push(...rows)
    slices.push({seed,...compare(rows)})
  }
  write('checkpoints',probe())
  const stats={controlled:compare(hrows),awake:compare(runs),counts,perWorld:slices}
  write('trajectories',stats)
  console.log(stats.controlled,stats.awake,counts)
  const first=runs.slice(0,180)
  console.log(first.slice(0,40).map(r=>r.f.options[r.f.chosen].seq).join(' '))
  console.log('First rest with backlog',first.findIndex(r=>r.f.queue&&r.f.options[r.f.chosen].seq==='Z'))
  console.log('Max queue',Math.max(...held.map(r=>r.f.queue)),Math.max(...runs.map(r=>r.f.queue)))
}
module.exports={best,predict,choose,replay,probe}
if(require.main===module)main()
