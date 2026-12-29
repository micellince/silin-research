'use strict'
const {A0,base,seeds,inherit,life,delta}=require('./core')
const L=require('./base/lab26'), R=require('./base/run'), M=require('./base/network')
const {model}=require('./core')
const N=512,G=16
const groups={train:{},drift:{learn:false},reset:{reset:true},fixed:{noEnergy:true},clone:{scale:0},steep:{end:4}}
const allowed=(e,threshold)=>e>=threshold
function child(id,g,last,opt){
  // 结算后的唯一传递通道。每个家庭在各组使用同一张新地图、相同的运动与出生噪声。
  const row=inherit(opt.reset?base():last.row,seeds(id,g).birth,opt.scale??delta)
  return {e:opt.noEnergy?A0:last.out.e,row}
}
function family(id,group,gate=0,limit=G){
  const opt=groups[group],history=[]
  let newborn={row:base(),e:A0}
  for(let g=0;g<limit;g++){
    const d=life(seeds(id,g),newborn.row,{...opt,e:newborn.e})
    history.push(d.out)
    if(!allowed(d.out.e,gate))return {history,baby:null}
    newborn=child(id,g+1,d,opt)
  }
  return {history,baby:newborn}
}
// 每张新图从同一起点，同时在祖先实际走过的观测上替所有被测网络试算。
// 选项、动作、本步结果和运动随机数固定。所有复测都冻结网络，不传入筛选结果。
function exam(id,lines,k){
  const s=seeds(id,k,true),odds=k<2?L.settings.main:L.odds(50,26,.30)
  const opts={learn:false,odds}
  const probes=Object.fromEntries(Object.entries(lines).map(([name,d])=>[name,
    {w:model(d.baby.row),changed:0,error:0,n:0}]))
  const ancestor=life(s,base(),{...opts,probe(f,o,actual,n,c){
    if(n%27)return
    for(const p of Object.values(probes)){
      const ps=R.predict(f,p.w)
      p.changed+=+(R.choose(f,ps,s.motion,n).chosen!==c)
      p.error+=Math.abs(ps[c].energy-actual);p.n++
    }
  }})
  const results={ancestor:ancestor.out}
  for(const [name,line] of Object.entries(lines)){
    const p=probes[name],d=life(s,line.baby.row,opts)
    results[name]={...d.out,different:p.changed,seen:p.n,probe:p.error/p.n}
  }
  return results
}
function run(id){
  const lines=Object.fromEntries(Object.keys(groups).map(name=>[name,family(id,name)]))
  return {id,lines,tests:[0,1,2,3].map(k=>exam(id,lines,k))}
}
module.exports={N,G,groups,family,child,allowed,run}
