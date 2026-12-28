'use strict'
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict')
const S=require('./world.js')
const lo=240001,n=512,flip=300
const dest=process.argv[2]||'results'
fs.mkdirSync(dest,{recursive:true})
function csv(name,rows){
  const keys=Object.keys(rows[0])
  fs.writeFileSync(path.join(dest,name+'.csv'),[keys.join(','),...rows.map(r=>keys.map(k=>r[k]).join(','))].join('\n')+'\n')
}
const sum=a=>a.reduce((s,x)=>s+x,0)
const avg=a=>sum(a)/a.length
const round=x=>Math.round(10000*x)/10000
// 按世界成对重抽，整个地图是一个样本，绝不把一千步当一千个独立样本。
function paired(deltas){
  const reps=Array.from({length:4000},(_,j)=>{
    let s=0
    for(let i=0;i<deltas.length;i++)s+=deltas[Math.floor(S.roll(81243,j,i)*deltas.length)]
    return s/deltas.length
  }).sort((a,b)=>a-b)
  return {mean:round(avg(deltas)),interval:[round(reps[99]),round(reps[3899])],
          win:deltas.filter(x=>x>0).length,tie:deltas.filter(x=>!x).length,loss:deltas.filter(x=>x<0).length}
}
function stats(rs){
  const a=key=>rs.map(r=>r[key])
  return {n:rs.length,mean:round(avg(a('life'))),survivors:sum(a('alive')),contacts:sum(a('count')),meals:sum(a('good')),
    precision:round(sum(a('good'))/sum(a('count'))),by60:rs.filter(r=>r.first&&r.first<=60).length,
    first60:round(avg(a('first').map(x=>x?Math.min(x,60):60))),waste:round(sum(a('waste'))/sum(a('good'))/S.GAIN),
    per100:round(100*sum(a('good'))/sum(a('cost')))}
}
const result={plan:{lo,n,flip,limit:S.MAX},densities:{}},runs=[],changes=[],probes=[]
// 首步向哪边转？视野内两个横向物体等距。世界中信号均可达，且无阻挡。
// 两侧交换，补能物类别也交换。测试时网络不再更新，非左右动作也计入分母。
function probe(seed,reward,scores,side,mode,E){
  const objects=[{a:0,b:-2,kind:side,seq:'LFF',cost:2.64},{a:0,b:2,kind:3-side,seq:'RFF',cost:2.64}]
  const eye={objects,can:true},a=S.control(eye,E,scores,mode,seed,7900).action
  return {a,hit:+(a===(side===reward?'L':'R'))}
}
for(const density of [9,6,12]){
  const rows=Object.fromEntries(S.modes.map(m=>[m,[]]))
  for(let seed=lo;seed<lo+n;seed++){
    const w=S.create(seed,density)
    for(const mode of S.modes){
      const r=S.run(w,mode)
      rows[mode].push(r)
      const {life,alive,E,count,good,first,waste,cost,scores}=r
      runs.push({density,seed,mode,food:w.good,life,alive,E:round(E),count,good,first,waste:round(waste),cost:round(cost),p1:round(scores[1]),p2:round(scores[2])})
    }
    if(density!==9)continue
    for(const reward of [1,2]){
      const r=S.run(w,'need',{limit:60,good:reward})
      assert.equal(r.life,60)
      for(const side of [1,2]){
        const low=probe(seed,reward,r.scores,side,'need',25)
        const full=probe(seed,reward,r.scores,side,'need',95)
        const blank=probe(seed,reward,[0,.5,.5],side,'need',25)
        probes.push({seed,reward,leftKind:side,contacts:r.count,p1:round(r.scores[1]),p2:round(r.scores[2]),
          low:low.a,full:full.a,lowHit:low.hit,fullHit:full.hit,changed:+(low.a!==full.a),blank:blank.hit})
      }
    }
    const update=S.run(w,'need',{flip})
    if(!update.onset)continue
    const freeze=S.run(w,'need',{flip,freeze:flip})
    assert.deepEqual(update.onset,freeze.onset)
    const z=update.onset
    changes.push({seed,old:w.good,beforeE:round(z.E),oldPreferred:+(z.scores[w.good]>z.scores[3-w.good]),
       timeToReverse:update.switched,updateLife:update.life-flip,frozenLife:freeze.life-flip,
       updateSurvives:update.alive,frozenSurvives:freeze.alive,updateMeals:update.winsAfter,frozenMeals:freeze.winsAfter})
  }
  const group={}
  for(const [mode,data] of Object.entries(rows)){
    const x=stats(data)
    if(mode!=='need')x.needMinus=paired(rows.need.map((r,i)=>r.life-data[i].life))
    group[mode]=x
  }
  result.densities[density]=group
  console.log('density',density)
  for(const [mode,g] of Object.entries(group))console.log(mode,g.mean,g.survivors,g.precision,g.waste,g.needMinus?.interval)
}
function probeStats(a){
  const m=k=>round(avg(a.map(p=>p[k])))
  return {trials:a.length,hungry:m('lowHit'),sated:m('fullHit'),changed:m('changed'),noTraining:m('blank')}
}
result.probe={all:probeStats(probes),touched:probeStats(probes.filter(p=>p.contacts>0)),
   color1:probeStats(probes.filter(p=>p.reward===1)),color2:probeStats(probes.filter(p=>p.reward===2))}
result.change={n:changes.length,oldPreferred:sum(changes.map(c=>c.oldPreferred)),recovered:changes.filter(c=>c.oldPreferred&&c.timeToReverse).length,
    updateLife:round(avg(changes.map(c=>c.updateLife))),frozenLife:round(avg(changes.map(c=>c.frozenLife))),
    updateSurvives:sum(changes.map(c=>c.updateSurvives)),frozenSurvives:sum(changes.map(c=>c.frozenSurvives)),
    updateMinusFrozen:paired(changes.map(c=>c.updateLife-c.frozenLife))}
console.log(result.probe,result.change)
csv('runs',runs);csv('probes',probes);csv('change',changes)
fs.writeFileSync(path.join(dest,'summary.json'),JSON.stringify(result,null,2)+'\n')
