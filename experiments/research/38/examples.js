'use strict'
// 按照报告中的特定时间点重放例子，验证文字没有把同拍动作与下一拍预测弄反。
// 这是只读探针，单帧对照使用完全相同的候选、模型、记忆和游走随机数。
const fs=require('node:fs'),assert=require('node:assert/strict')
const S=require('./world'),V=require('./base/world'),M=require('./base/network'),R=require('./base/run')
function pick(actor,mask){
  assert.equal(actor.plan,null)
  const {b,m,sight,net,motion,n}=actor
  const f=V.fromEye(sight,b.E,b.P,b.t,m)
  f.pointBits=actor.eye.bits
  const scores=f.options.map(o=>M.predict(net,f,o,mask))
  const {chosen,reason}=R.choose(f,scores,motion,n)
  return {path:f.options[chosen].seq,reason,
    ranked:f.options.map((o,i)=>[o.seq,scores[i].score]).sort((x,y)=>y[1]-x[1])}
}
const examples=[]
for(const [id,frame,visible,masked] of [[66,611,'Z','R'],[1634,317,'S','F'],[5,358,'F','F']]){
  let state
  const {trace}=S.run(id,'t45m24',{trace:true,probe:({t,parent:p})=>{
    if(t!==frame)return
    const {b}=p
    assert.equal(p.eye.pos,49)
    state={id,frame,direction:b.d,cell:b.p,energy:b.E,input:M.pixel(p.eye.pos),
      visible:pick(p,'none'),masked:pick(p,'point')}
  }})
  assert.equal(state.visible.path,visible)
  assert.equal(state.masked.path,masked)
  assert.equal(trace.frames[frame+1][0][4],visible)
  const fullOff=S.run(id,'t45m24',{trace:true,camera:'off'}).trace
  assert.equal(fullOff.frames[frame+1][0][4],masked)
  for(let t=0;t<=frame;t++)assert.deepEqual(fullOff.frames[t][0],trace.frames[t][0])
  examples.push(state)
}
const shots=[]
S.run(5,'t45m24',{probe:({t,parent:p,child:c,pr,cr})=>{
  if(![310,311,312,313,314,358,359,516].includes(t))return
  shots.push({t,body:p.b.p,other:c?.b.p??null,selfAct:pr.act,otherAct:cr?.act??null,
    ego:M.grid[p.eye.pos]??null,signal:p.eye.pos<0?null:M.pixel(p.eye.pos),
    scoreForForward:p.eye.last?.p[1]??null})
}})
assert.deepEqual(shots.map(x=>x.ego),[null,[1,0],[0,1],[-1,0],[-1,0],[-1,0],[-2,0],null])
assert.equal(shots[4].other,shots[3].body)
assert.equal(shots[6].otherAct,'L')
assert.equal(shots[5].other,shots[6].other)
assert.equal(Math.round(1000*shots[6].scoreForForward),906)
fs.writeFileSync('results/examples.json',JSON.stringify({shots,examples},null,2)+'\n')
console.log('Example positions, actions, forecast, single-input and full-life masks verified')
