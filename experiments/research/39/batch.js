'use strict'
const assert=require('node:assert/strict'),T=require('./pool'),C=require('./choices')
const ref=T.jsonl('reference/maps38.jsonl')
const all=T.jsonl('results/screen.jsonl').filter(x=>x.birth)
const part=process.argv[2]||'all'
assert(['old','new','all'].includes(part))
const todo=all.filter(v=>v.phase===part||part==='all')
assert(todo.length)
T.run(__filename,todo,x=>{
  const v=C.compare(x)
  if(x.phase==='old'){
    const d=v.rows.find(u=>u.arm==='live').direct,r=ref[x.id-1]
    assert.equal(d.n,r.decisions);assert.equal(d.changed,r.changed)
  }
  return v
},parts=>{
  for(const phase of part==='all'?['old','new']:[part]){
    const g=parts.filter(v=>v.paired.phase===phase)
    T.rows('results/'+phase+'.jsonl',g.flatMap(r=>r.rows))
    T.rows('results/'+phase+'-paired.jsonl',g.map(r=>r.paired))
    T.rows('results/'+phase+'-flips.jsonl',g.flatMap(r=>r.flips))
    console.log(phase,g.length,'families',g.length*C.names.length,'worlds',g.reduce((s,x)=>s+x.flips.length,0),'direct changes')
  }
})
