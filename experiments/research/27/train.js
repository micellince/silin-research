'use strict'
const fs=require('node:fs'),M=require('./network.js'),world=require('./world.js')
const {roll}=require('./original24.js')
const {I,H,O,A,B,C,S}=M
const MASKS=['none','energy','pressure','memory','sight']
const N=160,STEPS=160,TEST=48,EPOCHS=14
function dataset(lo,n){
  const data=[]
  for(let seed=lo;seed<lo+n;seed++){
    const ctx=world.create(seed)
    // 不同的观察者具有不同的睡眠频率。抽取数据的走法只依赖实际可见目标。
    const nap=[.004,.02,.08,.18][seed%4]
    for(let i=0;i<STEPS;i++){
      // 人工探针将两项身体读数独立干预。避免只从年龄猜困意或只从走法猜能量。
      ctx.b.E=.1+roll(seed,i,4001)*99.9
      ctx.b.P=roll(seed,i,4002)*100
      const f=world.observe(ctx),targets=f.options.filter(o=>o.kind)
      const moves=f.options.filter(o=>!o.kind&&o.seq!=='Z')
      const choices=roll(seed,i,4100)<nap?f.options.filter(o=>o.seq==='Z'):
        targets.length&&roll(seed,i,4101)<.84?targets:moves
      const o=choices[Math.floor(roll(seed,i,4102)*choices.length)]
      const y=world.step(ctx,o)
      const next=world.observe(ctx)
      data.push({seed,f,o,y:[y.energy/100,y.pressure/100,y.queue/10,y.empty,next.cells.filter(c=>c.kind>0).length/4]})
      world.recover(ctx)
    }
  }
  return data
}
function train(data,mask){
  const rows=data.map(({f,o,y})=>[M.sparse(M.encode(f,o,mask)),y])
  const w=new Float64Array(S),g=new Float64Array(S),mu=new Float64Array(S),nu=new Float64Array(S)
  const h=new Float64Array(H),dh=new Float64Array(H),out=new Float64Array(O)
  for(let j=0;j<S;j++)w[j]=(roll(2701,j,701)-.5)*.28
  w[C+3]=-2
  const weights=[4,4,2,.14,.4],batch=128
  let iter=0
  for(let epoch=0;epoch<EPOCHS;epoch++){
    for(let i=rows.length-1;i>0;i--){
      const j=Math.floor(roll(2701+epoch,i,800)*(i+1)),tmp=rows[i]
      rows[i]=rows[j];rows[j]=tmp
    }
    const lr=.00045+.0035*(1+Math.cos(Math.PI*epoch/EPOCHS))/2
    for(let pos=0;pos<rows.length;pos+=batch){
      g.fill(0)
      for(let r=pos;r<Math.min(pos+batch,rows.length);r++){
        const [x,y]=rows[r]
        M.forward(w,x,h,out);dh.fill(0)
        for(let k=0;k<O;k++){
          const grad=(out[k]-y[k])*weights[k]
          g[C+k]+=grad
          for(let j=0;j<H;j++){
            const off=B+k*H+j
            g[off]+=grad*h[j];dh[j]+=grad*w[off]
          }
        }
        for(let j=0;j<H;j++){
          if(h[j]<0)dh[j]*=.05
          g[A+j]+=dh[j]
        }
        for(let j=0;j<x.length;j+=2){
          const off=x[j],value=x[j+1]
          for(let i=0;i<H;i++)g[off+i]+=dh[i]*value
        }
      }
      ++iter
      const a=lr*Math.sqrt(1-.999**iter)/(1-.9**iter)
      for(let j=0;j<S;j++){
        const grad=g[j]/batch
        mu[j]=.9*mu[j]+.1*grad;nu[j]=.999*nu[j]+.001*grad*grad
        w[j]-=a*mu[j]/(Math.sqrt(nu[j])+1e-8)
      }
    }
  }
  return Array.from(w,v=>+v.toFixed(8))
}
function stats(rows,w,mask){
  const sums={energy:0,pressure:0,queue:0,emptyBrier:0,objects:0}
  let n=0,empty=0
  for(const {f,o,y} of rows){
    const p=M.predict(w,f,o,mask)
    n++;empty+=y[3]
    sums.energy+=Math.abs(p.energy-y[0]*100)
    sums.pressure+=Math.abs(p.pressure-y[1]*100)
    sums.queue+=Math.abs(p.queue-y[2]*10)
    sums.emptyBrier+=(p.empty-y[3])**2
    sums.objects+=Math.abs(p.objects-y[4]*4)
  }
  for(const k of Object.keys(sums))sums[k]=sums[k]/n
  return {n,empty,...sums}
}
if(require.main===module){
  const training=dataset(270001,N),holdout=dataset(271001,TEST)
  const results={I,H,O,S,N,STEPS,TEST,EPOCHS,trainN:training.length,testN:holdout.length,models:{}}
  fs.mkdirSync('results',{recursive:true})
  for(const mask of MASKS){
    const w=train(training,mask)
    if(mask==='none')fs.writeFileSync('results/weights.json',JSON.stringify(w)+'\n')
    const report={all:stats(holdout,w,mask),purple:stats(holdout.filter(r=>r.o.kind===3),w,mask),
      seenAB:stats(holdout.filter(r=>[1,2].includes(r.o.kind)&&r.f.mem[r.o.kind-1].n),w,mask)}
    results.models[mask]=report
    console.log(mask,report.all,report.seenAB.energy)
  }
  fs.writeFileSync('results/held.json',JSON.stringify(results,null,2)+'\n')
}
module.exports={train,dataset,stats}
