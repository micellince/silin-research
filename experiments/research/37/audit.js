'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'), S=require('./world'), W=require('./base/original24')
const C=require('./prior'), L=require('./base/lab26'), M=require('./base/network')
const almost=(x,y)=>assert.ok(Math.abs(x-y)<1e-9,x+' != '+y)
const cap=x=>Math.max(0,Math.min(100,x))
const n={solo:0,worlds:0,ticks:0,follow:0,release:0,contacts:0,blocked:0,swaps:0,sleeps:0,recovered:0}
// 窗口前后、刚好足够、站在原地、途经别格与两种交接门槛。
for(const [t,a,b,e,yes] of [[249,211,212,95,false],[250,211,212,60,true],[650,211,212,60,true],
  [651,211,212,95,false],[320,211,212,59.99999,false],[330,212,212,99,false],[340,212,211,99,false]]){
  assert.equal(S.enter(t,a,b,212,e),yes)
}
assert.equal(S.ready('duck',89,65),false)
assert.equal(S.ready('duck',200,23),false)
assert.equal(S.ready('duck',90,24),true)
assert.equal(S.ready('free',0,0),true)
assert.deepEqual([M.I,M.H,M.O,M.S],[328,32,5,10693])
// 枚举碰撞的三种形态。对同一个空格，不能让编号靠前的恒胜。
const winners=new Set()
for(let i=0;i<128;i++){
  let x={q:100},y={q:100}
  winners.add(S.resolve(99,101,x,y,i,77));assert.notEqual(x.q,y.q)
  assert.ok(x.q===100&&y.q===101||x.q===99&&y.q===100)
  x={q:100};y={q:100};assert.equal(S.resolve(99,100,x,y,i,77),1)
  x={q:99};y={q:99};assert.equal(S.resolve(99,100,x,y,i,77),2)
  x={q:100};y={q:99};assert.equal(S.resolve(99,100,x,y,i,77),0)
}
assert.equal(winners.size,2)
function solo(id){
  const z=S.asSeed(id)
  const orig=C.life({map:z.map,motion:z.parent},C.base(),{trace:true})
  const off=S.run(id,'duck',{off:true,trace:true,final:({parent})=>{
    assert.deepEqual(S.row(parent),orig.row)
    assert.equal(parent.updates,orig.out.updates)
  }})
  // 旧版的回放精度是三位小数。最终权重和体力仍按完整精度比较。
  assert.deepEqual(off.trace.frames.map(x=>x[0].slice(0,7).map((v,i)=>i===2||i===3?+v.toFixed(3):v)),orig.out.trace.frames)
  assert.equal(off.data.parentEnd,orig.out.e)
  n.solo++
}
const [part,total]=(process.env.S37_SHARD||'0/1').split('/').map(Number)
for(let i=1;i<=24;i++)if((i-1)%total===part)solo(i)
function replay(id,mode,ref){
  let prev=null,now,cool,marker=null,expectedRow=null,move=0,due=null,seen=null,positive=0
  let n0=0,hits=0,meal=null,zero=null,blocked=0,zero270=0
  // 用一套独立的世界时钟与资源表核账，每拍核对体力而不依赖回放的三位小数。
  const result=S.run(id,mode,{probe:({t,w,parent:p,child:c,pr,cr,data:r,s})=>{
    now=[{...p.b},c?{...c.b}:null]
    if(!t){
      cool=Uint32Array.from(w.kinds,k=>k===3?60:0)
      assert.equal(p.b.p,212);assert.equal(w.kinds[212],0);assert.equal(w.wall[212],0)
      prev=now;expectedRow=S.row(p);return
    }
    n.ticks++
    if(c){
      assert.equal(p.b.ready,c.b.ready);assert.notEqual(p.net.buffer,c.net.buffer)
      assert.notEqual(p.m,c.m);assert.notEqual(p.b.p,c.b.p)
      assert.equal(c.b.t,t-r.birth)
    }
    const followed=!!c&&!!prev[1]&&(r.release===null||t<=r.release)
    for(const [j,a] of [[0,pr],[1,cr]]){
      if(!a)continue
      const b=now[j],old=prev[j]
      assert.equal(b.t,old.t+1);assert.ok(!w.wall[b.p])
      assert.ok(b.P>=0&&b.P<=100&&b.E>=0&&b.E<=100)
      assert.ok(b.p===old.p||W.D.includes(b.p-old.p))
      if(a.moved){
        assert.equal(a.act,'F');assert.equal(b.p,old.p+W.D[old.d])
      }
      if(a.blocked){n.blocked++;assert.equal(old.p,b.p)}
      const k=+(!(j&&followed)&&a.moved&&cool[b.p]<=t-1)*w.kinds[b.p]
      assert.equal(a.hit,k)
      if(k){n.contacts++;cool[b.p]=t+90}
      const raw=k===3?L.amount(w.seed,t-1,b.p,L.settings.main):k===w.good?26:0
      assert.equal(a.dose,raw)
      if(a.act==='X'){
        assert.equal(old.E,0);assert.ok(b.E===0||b.E===8)
        if(b.E)n.recovered++
      }else{
        const price=({F:1,L:.64,R:.64,S:.4,Z:.4})[a.act]*(.25+(old.t/1000)**3)
        const before=cap(old.E-price+raw),born=j===0&&t===r.birth
        almost(b.E,before-(born?52:0))
        if(!j&&!marker&&t>=250&&t<=650&&b.p===212&&a.moved&&before>=60)marker=t
      }
    }
    for(const q of w.sites)assert.equal(p.b.ready[q],cool[q])
    if(c&&!prev[1]){
      assert.equal(t,marker);assert.equal(t,r.birth);almost(p.b.E+c.b.E,r.paidFrom)
      assert.equal(c.b.p,prev[0].p);assert.equal(c.b.E,52);assert.equal(c.b.P,0)
      assert.deepEqual(S.row(c),C.inherit(expectedRow,s.birth))
      assert.equal(c.m.get(0).previous,null)
      seen=new Set([c.b.p]);if(mode==='free')due=t
    }
    if(c&&prev[1]){
      if(c.b.p===prev[0].p&&p.b.p===prev[1].p)n.swaps++
      if(followed){
        n.follow++;assert.equal(cr.moved,pr.moved)
        assert.equal(c.b.p,pr.moved?prev[0].p:prev[1].p)
        assert.equal(c.b.p+W.D[c.b.d],p.b.p);assert.equal(c.n,0);assert.equal(c.updates,0)
        if(pr.act==='Z'){assert.equal(cr.act,'Z');n.sleeps++}
        seen.add(c.b.p);move+=+cr.moved;positive+=+(pr.dose>0)
        const [age,steps]=S.modes[mode]
        if(c.b.t>=age&&move>=steps)due??=t
      }else{
        assert.ok(c.n>0)
        const since=t-due
        if(cr.dose>0)meal??=since
        if(cr.empty)zero??=since
        if(since<=90){
          n0+=+cr.empty;hits+=+(cr.dose>0);blocked+=+(cr.blocked||pr.blocked)
        }
      }
      if(c.b.t<=270)zero270+=+cr.empty
    }
    if(c)assert.equal(r.release,due)
    if(t===r.release)n.release++
    if(!c)expectedRow=S.row(p)
    prev=now
  }}).data
  assert.equal(result.birth,marker)
  if(marker){
    assert.equal(result.release,due);assert.equal(result.together,due-marker)
    assert.equal(result.moves,move);assert.equal(result.meals,positive);assert.equal(result.distinct,seen.size)
    assert.equal(result.zero90,n0);assert.equal(result.positive90,hits);assert.equal(result.blocked90,blocked)
    assert.equal(result.zero270,zero270);assert.equal(result.firstGain,meal);assert.equal(result.firstZero,zero)
    assert.equal(result.positiveBeforeZero,+(meal!==null&&meal<=90&&(zero===null||meal<zero)))
  }
  if(ref)for(const [k,v] of Object.entries(result))assert.equal(ref[k],v,id+' '+mode+' '+k)
  n.worlds++
}
const file='results/worlds.jsonl'
if(fs.existsSync(file)){
  const rows=fs.readFileSync(file,'utf8').trim().split('\n').map(x=>JSON.parse(x))
  if(fs.existsSync('results/check.jsonl')){
    const extras=fs.readFileSync('results/check.jsonl','utf8').trim().split('\n').map(x=>JSON.parse(x))
    for(const r of extras){
      if(r.id<=rows.length)rows[r.id-1].push(...r.group)
      else rows.push(r.group)
    }
  }
  const full=process.argv.includes('--all')
  const picked=rows.filter((x,i)=>full||i%61===0||x[0].low||x[0].together>90||i===0||i===10)
  for(const a of picked)if((a[0].id-1)%total===part)for(const r of a)replay(r.id,r.mode,r)
}else for(let i=1;i<=10;i++)for(const mode of Object.keys(S.modes))replay(i,mode)
console.log(process.env.S37_SHARD?JSON.stringify(n):['Audit passed',n])
