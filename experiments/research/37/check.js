'use strict'
// 在六组主试验完成后，分文件补充纯距离对照与一批未见图。
const fs=require('node:fs'),os=require('node:os'),assert=require('node:assert/strict')
const {Worker,isMainThread,workerData,parentPort}=require('node:worker_threads')
const S=require('./world')
function test(id,base){
  const p=[]
  const focus=S.run(id,'t45m24',{probe:({parent:a})=>p.push([a.b.p,a.b.d,a.b.E,a.b.P])}).data
  if(base)assert.deepEqual(focus,base)
  if(!focus.birth)return {id,group:[focus]}
  const group=[focus]
  for(const m of (base?['m24']:['m24','free','duck','t180'])){
    const r=S.run(id,m).data
    assert.equal(r.birth,focus.birth);assert.equal(r.paidFrom,focus.paidFrom)
    if(m==='m24'){
      assert.equal(r.moves,24)
      assert.equal(Math.max(r.together,45),focus.together)
      if(r.together>=45)assert.deepEqual({...r,mode:focus.mode},focus)
    }
    group.push(r)
  }
  let diff=null
  const ctrl=S.run(id,'t45m24',{chargeOnly:true,probe:({t,parent})=>{
    const b=parent.b,old=p[t]
    if(t<=focus.release)assert.ok(b.p===old[0]&&b.d===old[1]&&b.E===old[2]&&b.P===old[3])
    if(diff===null&&(b.p!==old[0]||b.d!==old[1]))diff=t-focus.release
  }}).data
  assert.equal(ctrl.birth,focus.birth);assert.equal(ctrl.paidFrom,focus.paidFrom)
  return {id,group:base?group.slice(1):group,diff,ctrlE:ctrl.parentEnd}
}
if(!isMainThread){
  const results=workerData.map(x=>test(x.id,x.base))
  parentPort.postMessage(results)
}else{
  const old=fs.readFileSync('results/worlds.jsonl','utf8').trim().split('\n').map(x=>JSON.parse(x))
  const all=old.filter(r=>r[0].birth).map(r=>({id:r[0].id,base:r.find(a=>a.mode==='t45m24')}))
    .concat(Array.from({length:1024},(_,i)=>({id:2049+i})))
  const jobs=Math.max(1,Math.min(5,os.availableParallelism()-2,Number(process.env.JOBS||4)))
  Promise.all(Array.from({length:jobs},(_,k)=>new Promise((resolve,reject)=>{
    const w=new Worker(__filename,{workerData:all.filter((_,i)=>i%jobs===k)})
    w.on('message',resolve);w.on('error',reject);w.on('exit',code=>{if(code!==0)reject(Error('Worker exited with '+code))})
  }))).then(chunks=>{
    const rows=chunks.flat().sort((a,b)=>a.id-b.id)
    rows.forEach((v,i)=>assert.equal(v.id,all[i].id))
    const hold=rows.filter(x=>x.id>2048)
    fs.writeFileSync('results/check.jsonl',rows.map(x=>JSON.stringify(x)).join('\n')+'\n')
    console.log(hold.length+' new maps, '+hold.filter(x=>x.group[0].birth).length+' new births')
  }).catch(e=>{console.error(e);process.exitCode=1})
}
