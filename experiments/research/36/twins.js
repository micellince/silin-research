// 事后配对。实际的第 16 代与只换它出生种子的反事实版本。没有产生第二个真实子代。
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {Worker,isMainThread,workerData,parentPort}=require('node:worker_threads')
const {N,G,family}=require('./family'),{read}=require('./batch')
const {inherit,seeds,life}=require('./core'),{mix}=require('./base/original24')
function test(id){
  const ref=read(id),pre=family(id,'train',0,G-1).baby
  const last=life(seeds(id,G-1),pre.row,{e:pre.e})
  const birthA=seeds(id,G).birth,birthB=mix(0x61000000+id)
  const left=inherit(last.row,birthA),right=inherit(last.row,birthB)
  assert.deepEqual(left,ref.lines.train.baby.row)
  const scene=seeds(id,0,true),opt={e:72,learn:false,trace:true}
  const a=life(scene,left,opt).out,b=life(scene,right,opt).out
  assert.equal(a.e,ref.tests[0].train.e)
  const af=a.trace.frames,bf=b.trace.frames
  const t=af.findIndex((x,i)=>x[4]!==bf[i][4])
  assert.deepEqual(af.slice(0,t<0?af.length:t),bf.slice(0,t<0?bf.length:t))
  return {id,birthA,birthB,map:scene.map,kept:ref.lines.train.history.every(d=>d.e>=26),first:t,
   left:t<0?null:af[t][4],right:t<0?null:bf[t][4],endA:a.e,endB:b.e,
   maxChange:Math.max(...left.map((x,j)=>Math.abs(x-right[j])))}
}
function stats(r){
  const times=r.filter(x=>x.first>0).map(x=>x.first).sort((a,b)=>a-b)
  const count=f=>r.filter(f).length
  return {n:r.length,diverge:times.length,first10:count(x=>x.first>0&&x.first<=10),medianOfDiverged:[times[Math.floor((times.length-1)/2)],times[Math.floor(times.length/2)]],
    winA:count(x=>x.endA>=26&&x.endB<26),winB:count(x=>x.endB>=26&&x.endA<26),
    both:count(x=>x.endA>=26&&x.endB>=26),neither:count(x=>x.endA<26&&x.endB<26),
    maxChange:Math.max(...r.map(x=>x.maxChange))}
}
if(isMainThread){
 const n=Number(process.env.JOBS||6)
 Promise.all(Array.from({length:n},(_,i)=>new Promise((resolve,reject)=>{
   const worker=new Worker(__filename,{workerData:{i,n}})
   worker.on('message',resolve).on('error',reject)
 }))).then(a=>{
   const cases=a.flat().sort((a,b)=>a.id-b.id)
   assert.equal(cases.length,N)
   const all=stats(cases),kept=stats(cases.filter(x=>x.kept))
   console.log(all,kept,cases.find(x=>x.kept&&(x.endA>=26)!==(x.endB>=26)))
   fs.writeFileSync(__dirname+'/results/twins.json',JSON.stringify({all,kept,cases},null,2)+'\n')
 })
}else{
 const a=[]
 for(let i=workerData.i;i<N;i+=workerData.n)a.push(test(i))
 parentPort.postMessage(a)
}
