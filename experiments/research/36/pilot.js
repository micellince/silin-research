const W=require('./base/original24'), R=require('./base/run'), V=require('./base/world'),L=require('./base/lab26');
for(const slope of [1.5,1,0.85,4]){
 const a=[]
 for(let n=0;n<96;n++){
 const ctx=V.create(3650000+n),b=ctx.b
 let i=0,nd=0,sum=0,min=101
 while(b.t<1000){
 const f=V.observe(ctx),ps=R.predict(f),pick=R.choose(f,ps,3651000+n,i++)
 const opt=f.options[pick.chosen]
 for(const k of Object.keys(W.costs))W.costs[k]=({F:1,S:.4,R:.64,L:.64})[k]*(.25+(slope-.25)*(b.t/1000)**3)
 V.step(ctx,opt)
 if(b.t>800)sum+=b.E*opt.duration/200
 if(!b.E){nd++;V.recover(ctx)}
 }
 a.push({e:b.E,nd,sum})
 }
 console.log(slope,[.01,10,26,50,80,99].map(t=>a.filter(r=>r.e>=t).length), a.filter(r=>r.nd===0).length,a.map(r=>r.e).sort((a,b)=>a-b).filter((_,i)=>!(i%10)).map(Math.round),a.map(r=>r.sum).sort((a,b)=>a-b).filter((_,i)=>!(i%10)).map(Math.round))
}
