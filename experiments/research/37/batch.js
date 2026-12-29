'use strict'
const fs=require('node:fs'),os=require('node:os'),assert=require('node:assert/strict')
const {Worker,isMainThread,workerData,parentPort}=require('node:worker_threads')
const S=require('./world')
const N=2048
const sameBirth=['id','birth','firstEntry','low','entries','paidFrom','after']
function family(id){
  const p=[]
  const first=S.run(id,'duck',{probe:({parent:a})=>p.push([a.b.p,a.b.d,a.b.E,a.b.P])}).data
  if(first.birth===null)return [first]
  const a=[first]
  for(const mode of Object.keys(S.primary))if(mode!=='duck'){
    const alt=S.run(id,mode).data
    for(const k of sameBirth)assert.equal(first[k],alt[k])
    a.push(alt)
  }
  // 不把子代占用资源造成的分歧，当成扣费导致的分歧。
  let diff=null
  const ctrl=S.run(id,'duck',{chargeOnly:true,probe:({t,parent})=>{
    const b=parent.b,old=p[t]
    if(t<=first.release)assert.ok(b.p===old[0]&&b.d===old[1]&&b.E===old[2]&&b.P===old[3])
    if(diff===null&&(b.p!==old[0]||b.d!==old[1]))diff=t-first.release
  }}).data
  for(const k of sameBirth)assert.equal(first[k],ctrl[k])
  first.diff=diff
  first.ctrlE=ctrl.parentEnd
  return a
}
function batch(){
  const jobs=Math.max(1,Math.min(6,os.availableParallelism()-2,Number(process.env.JOBS||4)))
  let done=0
  return Promise.all(Array.from({length:jobs},(_,k)=>new Promise((res,rej)=>{
    const w=new Worker(__filename,{workerData:{k,jobs}})
    w.on('message',x=>{if(x.done){done+=x.done;if(done%256===0)console.log(done+'/'+N)}else res(x.rows)})
    w.on('error',rej)
    w.on('exit',code=>{if(code!==0)rej(Error('Worker exited with '+code))})
  }))).then(chunks=>{
    const rows=chunks.flat().sort((a,b)=>a[0].id-b[0].id)
    assert.equal(rows.length,N)
    rows.forEach((v,i)=>assert.equal(v[0].id,i+1))
    fs.mkdirSync('results',{recursive:true})
    fs.writeFileSync('results/worlds.jsonl.partial',rows.map(x=>JSON.stringify(x)).join('\n')+'\n')
    fs.renameSync('results/worlds.jsonl.partial','results/worlds.jsonl')
    console.log(N+' maps, '+rows.filter(v=>v[0].birth!==null).length+' births.')
  })
}
if(!isMainThread){
  const rows=[], {k,jobs}=workerData
  for(let id=k+1;id<=N;id+=jobs){
    rows.push(family(id))
    if(rows.length%32===0)parentPort.postMessage({done:32})
  }
  parentPort.postMessage({rows})
}else if(require.main===module)batch().catch(e=>{console.error(e);process.exitCode=1})
module.exports={family,N}
