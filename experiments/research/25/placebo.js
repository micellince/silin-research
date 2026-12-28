// 事后机制检查。紫球真实能量改为零，仍发送本该给出的学习信号。
// 静默对照组也有同样的物体，真实剂量与学习输入始终为 0。
'use strict'
const fs=require('node:fs'),L=require('./lab.js')
const rows=[]
for(let seed=250001;seed<=250512;seed++){
  const w=L.make(seed)
  for(const readout of ['sign','net']){
    const r=L.life(w,readout,2,'base',false,true).row
    rows.push({seed,readout,life:r.life,foods:r.hitFood,aim:r.aim,raw:r.raw,spill:r.spill,spent:r.spent})
  }
  const q=L.life(w,'net',0,'base').row
  rows.push({seed,readout:'silent',life:q.life,foods:q.hitFood,aim:q.aim,raw:q.raw,spill:q.spill,spent:q.spent})
}
const cols=Object.keys(rows[0])
fs.writeFileSync('results/placebo.csv',[cols.join(','),...rows.map(r=>cols.map(k=>r[k]).join(','))].join('\n')+'\n')
const diff={}
for(const [a,b] of [['sign','net'],['sign','silent'],['net','silent']]){
  const x=rows.filter(r=>r.readout===a),y=rows.filter(r=>r.readout===b)
  const vals=x.map((r,i)=>r.life-y[i].life),n=vals.length
  const mean=vals.reduce((s,r)=>s+r,0)/n
  const margin=1.96*Math.sqrt(vals.reduce((s,r)=>s+(r-mean)**2,0)/(n*(n-1)))
  diff[a+'Minus'+b]={mean,ci95:[mean-margin,mean+margin]}
}
const groups={}
for(const a of ['sign','net','silent']){
  const x=rows.filter(r=>r.readout===a)
  const avg=k=>x.reduce((s,r)=>s+r[k],0)/x.length
  groups[a]={avgLife:avg('life'),avgFood:avg('foods'),avgAim:avg('aim'),raw:avg('raw')}
}
console.log(groups,diff)
fs.writeFileSync('results/placebo.json',JSON.stringify({groups,diff},null,2)+'\n')
