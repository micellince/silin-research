'use strict'
// 所有观察者都旁听同一条物理轨迹，预测时只给当时所见。
// 只有真正重走的 off 世界会反馈到下一次选路。
const fs=require('node:fs'),os=require('node:os'),assert=require('node:assert/strict')
const {Worker,isMainThread,workerData,parentPort}=require('node:worker_threads')
const S=require('./world'),M=require('./base/network'),W=require('./base/original24')
const {Predictor,which}=require('./motion')
const first=1536,N=2304
const phase=(i)=>i<=first?'main':'held'
const top=p=>p.indexOf(Math.max(...p))
function controls(){
  const image=new Predictor('image'), motor=new Predictor('motor')
  return last=>{
    const {from,key,k,p,stop}=last
    const a=image.predict(from,key),b=motor.predict(from,key)
    // 留到看到真实结果之后才评分。两个对照的参数在此之前未接触本拍。
    const [x,y]=M.grid[from],goal=which(-x,-y)
    const out={from,key,k,goal,full:p[k],image:a.p[k],motor:b.p[k],hit:+(top(p)===k),
      hitImage:+(top(a.p)===k),hitMotor:+(top(b.p)===k),hitStay:+(k===0),
      stay:p[0],fill:goal<0?null:p[goal],ifWait:stop&&goal>=0?stop[goal]:null}
    image.fit(a,k);motor.fit(b,k)
    return out
  }
}
function family(id){
  const score=controls(),motion=[],people=[],observations=[]
  let firstFrame=null,orient=null,passive=0,birthMidPlan=false
  const {stats:s,data:r}=S.run(id,'t45m24',{measure:true,probe:({t,parent:p,child:c,data:r,pr,cr,w})=>{
    const q=p.b
    people.push([q.p,q.d,q.E,q.P,pr?.act??'-'])
    if(!c)return
    if(t===r.birth){
      firstFrame=p.eye.pos;orient=q.d
      birthMidPlan=!!p.plan
      assert.equal(firstFrame,M.index(1,0))
      assert.equal(c.eye.pos,M.index(1,0))
      assert.equal(p.eye.old,-1)
      assert.equal(w.kinds[c.b.p],0)
    }
    if(t<=r.release||r.release===null){
      assert.ok(p.eye.pos>=0&&c.eye.pos>=0)
      assert.equal(c.n,0)
      if(cr&&!cr.moved)passive++
      observations.push([t,p.eye.pos,c.eye.pos,p.b.p,p.b.d,c.b.p,c.b.d,pr.act,cr?.act??'-'])
    }
    if(p.eye.last){
      const a=score(p.eye.last),carried=r.release===null||t<=r.release
      if(carried){
        assert.equal(a.goal>=0,true)
        assert.equal(a.k,pr.moved?a.goal:0)
      }
      if(carried||(pr.moved&&a.goal>=0))motion.push({t,carried:+carried,moved:+pr.moved,...a})
    }
  }})
  const info={id,phase:phase(id),birth:r.birth,release:r.release,low:r.low,reason:r.reason,
    together:r.together,moves:r.moves,paidFrom:r.paidFrom,firstGain:r.firstGain,firstZero:r.firstZero,
    birthMidPlan,orient,passive,firstFrame,...s}
  if(!r.birth)return {info}
  assert.equal(r.reason,null)
  assert.equal(s.atFirstStep,M.index(-1,0))
  assert.equal(s.frames,r.together+1)
  assert.equal(s.seen,s.frames)
  assert.equal(s.childSeen,s.frames)
  assert.equal(s.front+s.rear,s.frames)
  assert.ok(s.rear>=r.moves)
  assert.equal(s.parentReads,1001)
  assert.equal(s.childReads,1001-r.birth)
  assert.equal(motion.filter(u=>u.carried&&u.moved).length,r.moves)
  // 除了圆点通道，其余视觉、随机流与生理条件相同。仍有一个真的幼崽。
  let diverged=null,actionDiff=null
  const black=S.run(id,'t45m24',{camera:'off',probe:({t,child,parent:p,pr})=>{
    const prev=people[t],b=p.b
    if(prev[0]!==b.p||prev[1]!==b.d)diverged??=t
    if(t&&prev[4]!==pr.act)actionDiff??=t
    if(t<=r.birth)assert.ok(prev[0]===b.p&&prev[1]===b.d&&prev[2]===b.E&&prev[3]===b.P)
    assert.equal(p.eye.pos,-1)
    if(child)assert.equal(child.eye.pos,-1)
  }})
  assert.equal(black.data.birth,r.birth);assert.equal(black.data.paidFrom,r.paidFrom)
  assert.equal(black.stats.seen,0);assert.equal(black.stats.decisions,0)
  Object.assign(info,{diverged,actionDiff,blankRelease:black.data.release})
  return {info,motion,observations}
}
function group(jobs){
  return Promise.all(Array.from({length:jobs},(_,i)=>new Promise((resolve,reject)=>{
    const w=new Worker(__filename,{workerData:{i,jobs}})
    w.on('message',resolve)
    w.on('error',reject);w.on('exit',n=>{if(n)reject(Error('worker exit '+n))})
  })))
}
function write(name,rows){
  const path='results/'+name+'.jsonl'
  fs.writeFileSync(path+'.partial',rows.map(v=>JSON.stringify(v)).join('\n')+'\n')
  fs.renameSync(path+'.partial',path)
}
if(require.main===module&&!isMainThread){
  const rows=[]
  for(let id=1+workerData.i;id<=N;id+=workerData.jobs)rows.push(family(id))
  parentPort.postMessage(rows)
}else if(require.main===module){
  const jobs=Math.min(6,Math.max(1,os.availableParallelism()-2),+process.env.JOBS||4)
  group(jobs).then(parts=>{
    const rows=parts.flat().sort((a,b)=>a.info.id-b.info.id),born=rows.filter(r=>r.info.birth)
    assert.equal(rows.length,N);rows.forEach((r,i)=>assert.equal(r.info.id,i+1))
    fs.mkdirSync('results',{recursive:true})
    write('maps',rows.map(r=>r.info))
    write('changes',born.map(r=>({id:r.info.id,steps:r.motion})))
    write('sights',born.map(r=>({id:r.info.id,frames:r.observations})))
    for(const k of ['main','held']){
      const g=born.filter(r=>r.info.phase===k)
      console.log(k,g.length,'births,',g.reduce((s,x)=>s+x.info.frames,0),'shared frames')
    }
  }).catch(e=>{console.error(e);process.exitCode=1})
}
module.exports={family,phase,first,N}
