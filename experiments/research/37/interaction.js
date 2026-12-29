'use strict'
// 事后核查。“亲代路径变化”有时源自碰撞，即使它仍想走同一步。
// 首次位置或朝向分开时，对照两次尝试的动作，避免把被挡误报为改主意。
const fs=require('node:fs'),assert=require('node:assert/strict'),S=require('./world')
const rows=fs.readFileSync('results/check.jsonl','utf8').trim().split('\n').map(v=>JSON.parse(v))
const out=[]
for(const v of rows){
  if(!v.group[0].birth)continue
  const id=v.id,x=S.run(id,'t45m24',{trace:true}),y=S.run(id,'t45m24',{chargeOnly:true,trace:true})
  const {birth,release}=x.data
  const path=x.trace.frames,ref=y.trace.frames
  const hit=path.findIndex(([p],i)=>p[0]!==ref[i][0][0]||p[1]!==ref[i][0][1])
  assert.equal(hit<0?null:hit-release,v.diff)
  assert.equal(y.data.parentEnd,v.ctrlE)
  for(let t=0;t<=release;t++){
    const [p]=path[t], [r]=ref[t]
    if(p.some((x,j)=>x!==r[j]))throw Error('Parents differ before release')
  }
  const info={id,birth,release,firstTurn:hit<0?null:hit,cause:'same'}
  if(hit>=0){
    const [p,c]=path[hit], [r]=ref[hit]
    assert.ok(hit>release)
    info.cause=p[4]===r[4]&&p[7]?'blocked':p[4]!==r[4]?'different':'other'
    assert.notEqual(info.cause,'other')
    Object.assign(info,{attempt:p[4],parentPos:p[0],parentE:p[2],childPos:c[0],childAct:c[4],
      refAttempt:r[4],refPos:r[0],refE:r[2],refDose:r[6]})
  }
  if(id===29){
    assert.equal(hit,481);assert.equal(path[479][1][6],26);assert.equal(info.refDose,26)
    assert.equal(info.childAct,'Z');assert.equal(info.attempt,'F');assert.equal(info.cause,'blocked')
    assert.equal(info.childPos,info.refPos)
  }
  out.push(info)
}
const totals={}
for(const [key,rows] of [['main',out.filter(r=>r.id<=2048)],['holdout',out.filter(r=>r.id>2048)]]){
  const count=f=>rows.filter(f).length
  totals[key]={n:rows.length,blocked:count(r=>r.cause==='blocked'),different:count(r=>r.cause==='different'),
    same:count(r=>r.cause==='same'),sleepingInWay:count(r=>r.cause==='blocked'&&r.childAct==='Z')}
}
console.log(totals)
fs.writeFileSync('results/first-difference.jsonl',out.map(r=>JSON.stringify(r)).join('\n')+'\n')
fs.writeFileSync('results/difference-counts.json',JSON.stringify(totals,null,2)+'\n')
