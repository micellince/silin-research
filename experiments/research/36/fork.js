// 同一后代换种子。复算每一次选项，定位“所选路线”和“实际动作”第一次不同。
const fs=require('node:fs'),assert=require('node:assert/strict')
const C=require('./core'),R=require('./base/run'),{family}=require('./family')
const cases=require('./results/twins.json').cases
const diffs=cases.filter(c=>c.kept&&(c.endA>=26)!==(c.endB>=26))
const examples=[diffs.reduce((a,b)=>b.first>a.first?b:a),diffs[0]]
function fork(d){
  const {id}=d
  const prev=family(id,'train',0,15).baby
  const last=C.life(C.seeds(id,15),prev.row,{e:prev.e})
  const old=R.choose
  function replay(birth){
    const decisions=[]
    R.choose=(f,ps,seed,n)=>{
      const u=old(f,ps,seed,n)
      const options=f.options.map((o,i)=>({seq:o.seq,name:o.name,score:ps[i].score,est:ps[i].energy}))
      decisions.push({before:f.t,e:f.E,pressure:f.P,taken:options[u.chosen],why:u.reason,ordered:options.sort((x,y)=>y.score-x.score)})
      return u
    }
    const result=C.life(C.seeds(id,0,true),C.inherit(last.row,birth),{learn:false,trace:true})
    R.choose=old
    return {decisions,out:result.out}
  }
  const a=replay(d.birthA),b=replay(d.birthB),fa=a.out.trace.frames,fb=b.out.trace.frames
  const j=a.decisions.findIndex((v,i)=>v.taken.seq!==b.decisions[i]?.taken.seq)
  assert.equal(a.out.e,d.endA);assert.equal(b.out.e,d.endB)
  assert.equal(d.first,fa.findIndex((x,i)=>x[4]!==fb[i][4]))
  assert.deepEqual(fa.slice(0,d.first),fb.slice(0,d.first))
  const frames=[fa,fb], t=a.out.trace
  return {record:{...d,lastCommonFrame:fa[d.first-1],firstChoice:[a.decisions[j],b.decisions[j]]},
    pack:{id,k:0,map:t.map,label:'家系 '+id+' · 只换出生种子',twin:true,first:d.first,open:d.first,odds:70,frames,
    pass:[d.endA>=26,d.endB>=26],good:t.good,items:t.kinds.flatMap((v,p)=>v?[[p,v]]:[]),walls:t.wall.flatMap((v,p)=>v?[p]:[])}}
}
if(require.main===module){
 const data=examples.map(x=>fork(x).record)
 fs.writeFileSync(__dirname+'/results/forks.json',JSON.stringify(data,null,2)+'\n')
 console.log(JSON.stringify(data,null,2))
}
module.exports={examples,fork}
