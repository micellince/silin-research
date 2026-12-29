'use strict'
// 事后检验。统计中的“看见它跟了一步”要求同一对象在移动前、后都可见。
// 单看一个像素消失，并不能据此知道对方移动到了哪一格。
const fs=require('node:fs'),assert=require('node:assert/strict')
const {Worker,isMainThread,workerData,parentPort}=require('node:worker_threads')
const S=require('./world'),W=require('./base/original24'),M=require('./base/network')
const all=fs.readFileSync('results/maps.jsonl','utf8').trim().split('\n').map(JSON.parse).filter(r=>r.birth)
const front=i=>i>=0&&M.grid[i][0]>=0
function test(ref){
  let prev=null, moving=0, left=0, absent=0,swapped=0,visibleBefore=false
  let forward=0, wait=0, waitAny=0, turn=0, stayed=0
  S.run(ref.id,'t45m24',{probe:({t,parent:p,child:c,pr,cr})=>{
    if(t===ref.birth-1){
      // 上一拍朝前第二格与下一拍正前方一格是同一处世界位置。
      visibleBefore=p.sight.visible.some(z=>z.a===2&&!z.b&&!z.wall)
        &&!p.sight.objects.some(z=>z.a===2&&!z.b)&&p.eye.bits.every(v=>v===0)
      assert(visibleBefore)
    }
    if(t===ref.birth){
      assert.equal(prev.q+2*W.D[prev.d],c.b.p)
      assert.equal(prev.q+W.D[prev.d],p.b.p)
      assert.equal(p.b.d,prev.d)
      assert.equal(p.eye.old,-1);assert.equal(p.eye.pos,M.index(1,0))
      assert.equal(p.eye.bits[14],1)
      assert(!p.eye.last)
    }
    if(t>ref.birth&&t<=ref.release){
      if(pr.act==='S')waitAny++
      if(prev.pos===49){
        if(pr.moved)forward++
        else if(pr.act==='S')wait++
        else if(pr.act==='L'||pr.act==='R')turn++
        else stayed++
      }
      if(pr.moved){
        assert(cr.moved)
        assert.equal(c.b.p,prev.q);assert.equal(p.eye.pos,49)
        assert.equal(p.eye.bits[49],1);assert(p.eye.last)
        if(front(prev.pos))left++;else absent++
        if(prev.c===p.b.p)swapped++
        moving++
      }
    }
    prev={q:p.b.p,d:p.b.d,pos:p.eye.pos,c:c?.b.p}
  }})
  assert.equal(moving,ref.moves);assert.equal(left+absent,moving)
  // 同一张图再次运行，只有对方的圆点通道限制在前半圈。
  // 允许这次操作通过行动改变后续位置。单独计数，不能与固定轨迹的逐帧裁切混合。
  let realMoves=0,complete=0,lost=0,none=0
  const half=S.run(ref.id,'t45m24',{camera:'front',probe:({t,data:r,parent:p,child:c,pr})=>{
    if(!c||t===r.birth||r.release!==null&&t>r.release||!pr.moved)return
    realMoves++
    assert.equal(p.eye.pos,-1)
    if(!p.eye.last)none++
    else if(p.eye.last.k===5)lost++
    else complete++
  }})
  assert.equal(half.data.birth,ref.birth)
  assert.equal(half.data.release!==null,true)
  assert.equal(half.data.moves,realMoves)
  assert.equal(complete,0);assert.equal(lost+none,realMoves)
  return {id:ref.id,phase:ref.phase,empty:+visibleBefore,moving,left,absent,swapped,
    forward,wait,waitAny,turn,stayed,both:+(forward>0&&wait>0),
    realMoves,complete,lost,none,realFrames:half.stats.frames,realSeen:half.stats.seen}
}
if(!isMainThread){
  const part=[]
  for(let i=workerData.i;i<all.length;i+=workerData.jobs)part.push(test(all[i]))
  parentPort.postMessage(part)
}else{
  const jobs=Math.min(6,Math.max(1,Number(process.env.JOBS)||4))
  Promise.all(Array.from({length:jobs},(_,i)=>new Promise((resolve,reject)=>{
    const w=new Worker(__filename,{workerData:{i,jobs}})
    w.on('message',resolve);w.on('error',reject);w.on('exit',n=>{if(n)reject(Error('failed '+n))})
  }))).then(parts=>{
    const rows=parts.flat().sort((a,b)=>a.id-b.id)
    assert.deepEqual(rows.map(x=>x.id),all.map(x=>x.id))
    const keys=Object.keys(rows[0])
    const csv=[keys,...rows.map(x=>keys.map(k=>x[k]))].map(r=>r.join(',')).join('\n')
    fs.writeFileSync('results/visibility.csv',csv+'\n')
    const summary={}
    for(const batch of ['main','held','total']){
      const sub=rows.filter(x=>x.phase===batch||batch==='total')
      summary[batch]={maps:sub.length}
      for(const k of keys.slice(2))summary[batch][k]=sub.reduce((n,x)=>n+x[k],0)
    }
    fs.writeFileSync('results/visibility.json',JSON.stringify(summary,null,2)+'\n')
    console.log(summary)
  }).catch(e=>{console.error(e);process.exitCode=1})
}
