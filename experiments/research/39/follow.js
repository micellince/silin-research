'use strict'
// 只调查首次分叉。验证每个分叉前的完整身体经历与候选是否相同，
// 在同一输入上交换体力读出的 32 个权重，检验延后的分叉能否跟着换边。
const T=require('./pool'),C=require('./choices'),M=require('./base/network'),R=require('./base/run')
const assert=require('node:assert/strict'),S=require('./world')
const ids=T.jsonl('results/screen.jsonl').filter(r=>r.birth)
const pairs=new Map(['old','new'].flatMap(k=>T.jsonl('results/'+k+'-paired.jsonl')).map(p=>[p.id,p]))
const K=['early','live']
function work(r){
  const {birth,id,phase}=r,v=pairs.get(id)
  const trials=K.flatMap(k=>{
    const timing=v.effects[k+'-hidden']
    if(timing.route===null)return []
    return [{k,...timing}]
  })
  if(!trials.length)return []
  const events={}
  for(const arm of ['hidden',...trials.map(x=>x.k)]){
    const run=events[arm]={history:[],choices:new Map(),hits:[],rel:null}
    const {data}=S.run(id,'t45m24',{...C.arms[arm],until:birth+350,
      probe:({t,parent:a,child:c,pr,cr,w,data})=>{
        if(t<birth)return
        const b=(actor,step)=>[actor.b.p,actor.b.d,actor.b.E,actor.b.P,actor.b.t,actor.n,step?.act,step?.blocked,step?.hit,step?.dose]
        run.history.push([b(a,pr),b(c,cr),data.release])
        if(t>birth&&pr.hit)run.hits.push([t,pr.hit===3?'P':pr.hit===w.good?'G':'B',pr.dose,a.b.p])
      },
      watch:({t,a,f,scores,pick})=>{
        const d=t-birth+1
        if(!trials.some(x=>x.route===d))return
        const w=a.net.slice(),i=a.n-1
        assert.deepEqual(scores,R.predict(f,w));assert.deepEqual(pick,R.choose(f,scores,a.motion,i))
        const opts=f.options.map(o=>o.seq)
        const net={w,i,f,scores,pick,seed:a.motion,opts}
        run.choices.set(d,net)
      }})
    run.rel=data.release
  }
  const good=(()=>{let g; S.run(id,'t45m24',{until:1,probe:({w})=>g=w.good});return g})()
  return trials.map(({k,route:d,act,body,hit,purple,choice})=>{
    const a=events[k],b=events.hidden
    const u=a.choices.get(d),v=b.choices.get(d)
    assert(u&&v)
    assert.deepEqual(a.history.slice(0,d),b.history.slice(0,d))
    const clean=f=>({...f,point:null,pointBits:null})
    assert.deepEqual(clean(u.f),clean(v.f));assert.equal(u.i,v.i);assert.equal(u.seed,v.seed)
    assert(!v.f.point)
    const show=(f,w)=>{
      const ps=R.predict(f,w),z=R.choose(f,ps,u.seed,u.i),i=z.chosen,o=f.options[i],top=R.best(ps)
      return {path:o.seq,type:C.kind(o,good),why:z.reason,first:C.kind(f.options[top],good),
        gap:ps[top].score-Math.max(...ps.map((p,i)=>i===top?-Infinity:p.score))}
    }
    const replace=(target,donor)=>{
      const w=target.w.slice()
      for(let j=0;j<M.H;j++)w[M.B+j]=donor.w[M.B+j]
      return show(target.f,w)
    }
    const seen=show(u.f,u.w),hidden=show(v.f,v.w),atOnce=show(v.f,u.w),
      swapIn=replace(v,u),swapOut=replace(u,v)
    assert.notEqual(seen.path,hidden.path)
    const noNow=!u.f.point
    if(noNow){
      assert.deepEqual(u.f,v.f)
      assert.deepEqual(seen,swapIn);assert.deepEqual(hidden,swapOut)
      assert.deepEqual(seen,atOnce)
    }
    assert.equal(choice===d,(seen.type==='P')!==(hidden.type==='P'))
    if(k==='early'&&d>45)assert(noNow)
    const t=birth+d-1
    const hits=x=>x.hits.filter(y=>y[0]>t&&y[0]<=t+45)
    const screen=u.f.options.map((o,i)=>({type:C.kind(o,good),path:o.seq,score:u.scores[i].score,without:v.scores[i].score}))
    return {id,phase,arm:k,birth,t,d,act,body,hit,purple,choice,dot:u.f.point,
      child:a.history[d-1][1][0],pos:a.history[d-1][0][0],dir:a.history[d-1][0][1],E:u.f.E,P:u.f.P,
      dual:C.tag(u.f,good).purple&&C.tag(u.f,good).solid,seen,hidden,atOnce,swapIn,swapOut,
      gap:Math.hypot(...Array.from(u.w.slice(M.B,M.B+M.H),(s,j)=>s-v.w[M.B+j])),
      aloneAt:a.history[d-1][2],window:Math.min(351-d,45),paths:screen,visHits:hits(a),offHits:hits(b)}
  })
}
T.run(__filename,ids,work,x=>{
  const all=x.flat()
  T.rows('results/first-forks.jsonl',all)
  for(const phase of ['old','new'])for(const arm of K){
    const a=all.filter(r=>r.phase===phase&&r.arm===arm),late=a.filter(r=>r.d>45)
    console.log(phase,arm,a.length,late.length,late.filter(r=>!r.dot).length,late.filter(r=>r.choice===r.d).length)
  }
})
