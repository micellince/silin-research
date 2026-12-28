'use strict'
const L=require('./lab.js')
const W=require('./original24.js')
const assert=require('node:assert/strict'),fs=require('node:fs')
const read=name=>JSON.parse(fs.readFileSync('results/'+name+'.json','utf8'))
const csv=name=>fs.readFileSync('results/'+name+'.csv','utf8').trim().split('\n').slice(1)
const b=read('base'),s=read('summary'),p=read('placebo')
assert.equal(b.matchedFullWander,512)
for(const [k,n] of Object.entries({life:512*18,probe:512*72,fork:512*24,base:512*4,placebo:512*3})){
  const data=csv(k)
  assert.equal(data.length,n)
  assert(!data.some(row=>/undefined|NaN|Infinity/.test(row)))
}
for(const k of Object.keys(s.life)){
 const a=s.life[k]
 assert(a.targetedContacts<=a.touch&&a.aimed<=a.accessible)
 assert.equal(a.raw,(a.wins-a.losses)*(+k.split('/')[1])||0)
 if(k.startsWith('full/')){assert.equal(a.aimed,0);assert.equal(a.alive,512)}
 if(k.includes('/0/sign'))assert.deepEqual(a,s.life[k.replace('/sign','/net')])
}
const eq=(x,y)=>assert(Math.abs(x-y)<1e-7)
for(const a of Object.values(p.groups))assert.equal(a.raw,0)
for(let seed=250001;seed<250025;seed++){
 const w=L.make(seed),v=W.create(seed)
 assert.deepEqual(w.wall,v.wall)
 assert.deepEqual(w.sites.slice(0,18),v.sites)
 for(const supply of ['base','buffer','full']){
   const A=L.life(w,'sign',2,supply,true),B=L.life(w,'net',2,supply,true)
   const blank=L.life(w,'net',0,supply,true)
   assert.deepEqual(A.frames.slice(0,61),B.frames.slice(0,61))
   assert.deepEqual(A.frames.slice(0,61),blank.frames.slice(0,61))
   for(const r of [A,B,blank]){
     const x=r.row
     assert.equal(r.frames.length,x.life+1)
     eq(x.end,Math.max(0,W.START+x.extra-x.spent+x.totalIntake-x.spill))
     for(const f of r.frames){
       assert(f.E>=0&&f.E<=100)
       if(f.t<60)assert(!f.eye.objects.some(q=>q.kind===3))
       if(f.act?.plan)assert(f.eye.objects.includes(f.act.plan))
       if(f.last?.t===f.t)assert.equal(f.last.delta,L.amount(seed,f.t-1,f.p,x.A))
     }
   }
   if(supply==='full')assert.deepEqual(A.frames.map(f=>f.p),B.frames.map(f=>f.p))
 }
 for(const fee of [.5,2,6,10])for(const info of ['use','sham','locked']){
   const r=L.junction(seed,18,fee,info,true)
   assert.equal(r.row.paid+r.row.eat+r.row.skip,256)
   assert.equal(18*(r.row.wins-r.row.losses)-fee*r.row.paid,r.row.net)
   for(const f of r.log){
     if(f.choice!==2)assert.equal(f.signal,null)
     if(f.choice===2&&info==='locked')assert.equal(f.take,1)
     assert(50+f.gain>0&&50+f.gain<100)
     if(f.t>1600)assert.deepEqual(f.root,r.log[1599].root)
   }
 }
}
const w=L.make(250001)
const [a,c]=['sign','net'].map(rd=>L.life(w,rd,2,'base',true).frames)
assert.equal(a.findIndex((f,i)=>f.act?.action!==c[i].act?.action),235)
assert.deepEqual(a[235].eye,c[235].eye)
assert.equal(a[235].E,c[235].E)
assert.equal(a[235].act.plan.kind,3)
assert.equal(c[235].act.plan,null)
assert.equal(a[235].act.action,'R');assert.equal(c[235].act.action,'L')
console.log('OK: paired replay, 24 seed trajectory checks, 4 energy levels at the fork toll, frozen evaluation, all row totals')
