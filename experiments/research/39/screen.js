'use strict'
const S=require('./world'),T=require('./pool'),assert=require('node:assert/strict')
const old=T.jsonl('reference/maps38.jsonl')
assert.equal(old.length,2304)
const ids=old.map(x=>x.id).concat(Array.from({length:8192},(_,i)=>10001+i))
const seeds=ids.map(id=>S.asSeed(id).map)
assert.equal(new Set(seeds).size,ids.length)
function screen(id){
  const {data:r}=S.run(id,'t45m24',{screen:true})
  if(id<=2304)for(const k of ['birth','paidFrom','low'])assert.equal(r[k],old[id-1][k])
  return {id,phase:id<=2304?'old':'new',birth:r.birth,paidFrom:r.paidFrom,low:r.low,
          filter:r.birth?'yes':r.low?'low':'miss'}
}
T.run(__filename,ids,screen,out=>{
  T.rows('results/screen.jsonl',out)
  for(const k of ['old','new']){
    const a=out.filter(x=>x.phase===k)
    console.log(k,a.length,'birth',a.filter(x=>x.birth).length,'low',a.filter(x=>!x.birth&&x.low).length)
  }
})
