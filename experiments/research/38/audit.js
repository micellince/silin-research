'use strict'
// 独立几何检查采用线段与闭方格求交，不复用传感器的栅格游走。
// 每张图再另跑一次，核对眼睛、真实编码、收费和每一步的先后。
const assert=require('node:assert/strict'),fs=require('node:fs')
const W=require('./base/original24'),M=require('./base/network'),V=require('./base/world')
const S=require('./world'),C=require('./prior'),{family,N}=require('./collect')
const {Worker,isMainThread,workerData,parentPort}=require('node:worker_threads')
const grid=31
const east=[1,0,-1,0],south=[0,1,0,-1]
const xy=p=>[p%grid,Math.floor(p/grid)]
function local(b,q) {
  const [x,y]=xy(b.p),[u,v]=xy(q)
  return [east[b.d]*(u-x)+south[b.d]*(v-y),-south[b.d]*(u-x)+east[b.d]*(v-y)].map(x=>x||0)
}
function clear(w,p,q){
  const [x,y]=xy(p),[u,v]=xy(q)
  if(x===u&&y===v||(x-u)**2+(y-v)**2>25)return false
  for(let j=Math.min(y,v);j<=Math.max(y,v);j++)
    for(let i=Math.min(x,u);i<=Math.max(x,u);i++){
      if(i===u&&j===v||!w.wall[j*grid+i])continue
      let lo=0,hi=1
      if(x!==u){
        const a=(i-x-.5)/(u-x),b=(i-x+.5)/(u-x)
        lo=Math.max(lo,Math.min(a,b));hi=Math.min(hi,Math.max(a,b))
      }
      if(y!==v){
        const a=(j-y-.5)/(v-y),b=(j-y+.5)/(v-y)
        lo=Math.max(lo,Math.min(a,b));hi=Math.min(hi,Math.max(a,b))
      }
      if(lo<=hi+1e-11)return false
    }
  return true
}
function geometry(){
  let rays=0,occluded=0,routes=0
  assert.equal(W.W,31);assert.equal(W.H,21);assert.equal(M.grid.length,80)
  assert.equal(M.I,618);assert.equal(M.S,19973)
  assert.deepEqual([M.pixel(M.index(1,0)),M.pixel(M.index(-1,0))],[106,351])
  for(const seed of [53,114,229]){
    const {w,b}=C.fresh(seed,72)
    b.t=300
    for(let p=0;p<w.wall.length;p++)if(!w.wall[p])for(let d=0;d<4;d++){
      b.p=p;b.d=d
      const [x,y]=xy(p)
      const view=W.sense(w,b),set=new Set(view.visible.map(t=>t.a*17+t.b))
      for(let j=Math.max(0,y-5);j<=Math.min(y+5,20);j++)
        for(let i=Math.max(0,x-5);i<=Math.min(x+5,30);i++){
          const q=j*grid+i,[a,c]=local(b,q)
          const can=clear(w,p,q)
          assert.equal(set.has(a*17+c),can)
          if(!can&&(i-x)**2+(j-y)**2<=25&&q!==p)occluded++
          rays++
        }
      for(const o of view.objects)if(o.seq){
        let m=p,f=d;const end=p+o.a*W.D[d]+o.b*W.D[(d+1)%4]
        for(const action of o.seq){
          if(action==='F'){
            m+=W.D[f]
            assert.equal(w.wall[m],0)
            if(m!==end)assert.equal(w.kinds[m],0)
          }else f=(f+(action==='L'?3:1))%4
        }
        assert.equal(m,end)
        routes++
      }
    }
  }
  return {rays,occluded,routes}
}
function checkEye(actor,other,w,t,totals){
  const b=actor.b
  const point=other&&clear(w,b.p,other.b.p)?local(b,other.b.p):null
  const expected=point?M.index(...point):-1
  assert.equal(actor.eye.pos,expected)
  assert.equal(actor.eye.bits.reduce((a,b)=>a+b,0),Number(!!point))
  assert.equal(actor.eye.frames,b.t+1)
  assert.equal(actor.sight.point===null,expected<0)
  if(other&&expected<0){
    const [a,r]=local(b,other.b.p)
    if(a*a+r*r<=25)totals.wall++
    else totals.range++
  }
  totals.eyes++
  // 真正的前半圈传感器，遮住点位而不改变食物和非视觉信息。
  if(other&&expected>=0){
    const bare={p:b.p,d:b.d,t,ready:b.ready}
    assert.deepEqual(W.sense(w,bare,other.b.p,'front').point,point[0]>=0?point:null)
    assert.equal(W.sense(w,bare,other.b.p,'off').point,null)
    const f=V.fromEye(actor.sight,b.E,b.P,b.t,actor.m);f.pointBits=actor.eye.bits
    const o=f.options[0]
    const yes=M.encode(f,o), no=M.encode(f,o,'point')
    assert.equal(yes[M.pixel(expected)],1);assert.equal(no[M.pixel(expected)],0)
    let changed=0
    for(let j=0;j<yes.length;j++)changed+=+(yes[j]!==no[j])
    assert.equal(changed,1)
    totals.encoded++
  }
}
function check(id,ref,totals){
  let prev=null,lastBirth=null,moves=0,leaving=false
  const {data,stats}=S.run(id,'t45m24',{measure:true,probe:({t,w,parent:p,child:c,pr,cr,data:r})=>{
    if(!t){
      assert.equal(w.start,325);assert.equal(w.sites.length,38)
      for(const k of [0,1,-1,31,-31]){
        assert.equal(w.wall[325+k],0);assert.equal(w.kinds[325+k],0)
      }
    }
    totals.ticks+=+(t>0)
    checkEye(p,c,w,t,totals)
    if(c){
      checkEye(c,p,w,t,totals)
      assert.notEqual(p.net.buffer,c.net.buffer)
      assert.notEqual(p.eye.head.w.buffer,c.eye.head.w.buffer)
      assert.notEqual(p.b.p,c.b.p)
      assert.equal(p.b.ready,c.b.ready)
      assert.equal(c.b.t,t-r.birth)
      if(!lastBirth){
        lastBirth=t
        assert.ok(t>=250&&t<=650&&pr.moved&&p.b.p===325)
        assert.ok(r.paidFrom>=60);assert.equal(r.paidFrom,p.b.E+52)
        assert.equal(c.b.E,52)
        assert.equal(c.b.p,325+W.D[p.b.d])
        assert.equal(p.eye.old,-1)
        assert.equal(p.eye.pos,14);assert.equal(c.eye.pos,14)
        assert.equal(p.eye.head.updates,0);assert.equal(c.eye.head.updates,0)
        totals.births++
      }else if(!leaving){
        assert.equal(c.b.p,pr.moved?prev.p:prev.c)
        assert.equal(cr.moved,pr.moved)
        assert.equal(c.n,0)
        assert.equal(p.eye.head.updates,t-lastBirth)
        assert.equal(c.eye.head.updates,t-lastBirth)
        if(cr.moved){
          if(c.b.p===prev.p&&p.b.p===prev.c)totals.swaps++
          moves++;assert.equal(p.eye.pos,49)
        }
        if(c.b.t>=45&&moves>=24){assert.equal(r.release,t);leaving=true}
        else assert.equal(r.release,null)
        totals.paired++
      }
      if(cr&&cr.moved)assert.equal(c.b.p,prev.c+W.D[prev.d])
    }
    prev={p:p.b.p,c:c?.b.p,d:c?.b.d}
  }})
  assert.equal(lastBirth,data.birth)
  for(const [k,v] of Object.entries(stats))assert.equal(ref[k],v)
  for(const key of ['birth','release','reason','together','moves','paidFrom'])assert.equal(ref[key],data[key])
  totals.maps++
}
const read=name=>fs.readFileSync('results/'+name+'.jsonl','utf8').trim().split('\n').map(a=>JSON.parse(a))
if(!isMainThread){
  const out={maps:0,births:0,eyes:0,encoded:0,wall:0,range:0,ticks:0,swaps:0,paired:0}
  const rows=read('maps')
  for(let i=workerData.i;i<rows.length;i+=workerData.jobs)check(i+1,rows[i],out)
  parentPort.postMessage(out)
}else{
  const jobs=Math.min(6,Math.max(1,Number(process.env.JOBS)||4))
  const start=async()=>{
    const total=geometry()
    const rows=read('maps')
    assert.equal(rows.length,N)
    const parts=await Promise.all(Array.from({length:jobs},(_,i)=>new Promise((yes,no)=>{
      const w=new Worker(__filename,{workerData:{i,jobs}})
      w.on('message',yes);w.on('error',no);w.on('exit',n=>{if(n)no(Error('worker failed '+n))})
    })))
    for(const item of parts)for(const [k,v] of Object.entries(item))total[k]=(total[k]||0)+v
    assert.equal(total.maps,N);assert.equal(total.ticks,N*1000)
    assert.equal(total.births,rows.filter(x=>x.birth).length)
    for(const i of [1,3,5,351,1536,1701,2269,2304])assert.deepEqual(family(i).info,rows[i-1])
    console.log(total)
    fs.writeFileSync('results/audit.json',JSON.stringify(total,null,2)+'\n')
  }
  start().catch(e=>{console.error(e);process.exitCode=1})
}
