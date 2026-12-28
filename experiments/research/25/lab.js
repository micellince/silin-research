// 25 · 兼容浏览器和 Node。地图、视野、动作及饥饿均来自 24 的冻结副本。
const Lab25 = (() => {
  'use strict'
  const W = typeof DotWorld !== 'undefined' ? DotWorld : require('./original24.js')
  const {roll, GAIN, WAIT, MAX, START, costs, D} = W
  const START_RISK=60
  const NEW=3
  // 三个独热输入各有一个权重，输出的单位是能量。两组的区别仅在学习目标。
  // 空白经验给可能的物体相同初值，避免写入对特定颜色的追求。
  function beliefs(readout,prior=1) {
    const n=[0,prior,prior,prior], v=[0,13,13,13]
    function see(k,delta) {
      const y=readout==='sign' ? (delta>0 ? GAIN : 0) : delta
      v[k]+=(y-v[k])/++n[k]
    }
    return {n,v,see}
  }
  function make(seed) {
    const w=W.create(seed,12)
    w.purple=w.sites.slice(18)
    for(const q of w.purple)w.kinds[q]=NEW
    return w
  }
  // 首次出现后，每次紫球接触用外生的地点 × 时刻随机数，不向控制器透露。
  function amount(seed,t,q,A){return (roll(seed,t,100+q)<.5?1:-1)*A}
  function life(w,readout,A,supply,trace=false,sham=false){
    const b={p:w.start,d:w.orient,E:START,t:0,ready:new Int32Array(W.W*W.H)}
    for(const q of w.purple)b.ready[q]=START_RISK
    const net=beliefs(readout),frames=trace?[]:null
    const out={seed:w.seed,readout,A,supply,visible:0,aim:0,early:0,touch:0,directed:0,
      wins:0,losses:0,raw:0,absorbed:0,first:0,hitFood:0,extra:0,spent:0,spill:0,totalIntake:0}
    let last=null
    function snap(eye,act){
      return {t:b.t,p:b.p,d:b.d,E:b.E,active:w.sites.filter(q=>b.ready[q]<=b.t),
        act,last,eye,values:net.v.slice(),count:out.touch,aim:out.aim,raw:out.raw}
    }
    while(b.E>0&&b.t<MAX){
      const add=Math.min(100-b.E,supply==='full'?100:supply==='buffer'?.6:0)
      out.extra+=add;b.E+=add
      const eye=W.sense(w,b)
      const scores=net.v.map(x=>x/GAIN)
      const act=W.control(eye,b.E,scores,'need',w.seed,b.t)
      if(frames)frames.push(snap(eye,act))
      if(eye.objects.some(o=>o.kind===NEW&&o.seq))out.visible++
      const aims=act.plan?.kind===NEW
      if(aims){out.aim++;if(b.t<120)out.early++}
      const a=act.action
      b.E-=costs[a];out.spent+=costs[a]
      if(a==='L'||a==='R')b.d=(b.d+(a==='L'?3:1))%4
      if(a==='F'&&eye.can){
        b.p+=D[b.d]
        const k=w.kinds[b.p]
        if(k&&b.t>=b.ready[b.p]){
          const sensed=k===NEW?amount(w.seed,b.t,b.p,A):k===w.good?GAIN:0
          const delta=sham&&k===NEW?0:sensed
          const room=100-b.E
          b.ready[b.p]=b.t+1+WAIT
          // 身体能读到入口处的原始剂量。容量限制只影响实际储存，额外补能不入学习。
          net.see(k,sensed)
          if(k===NEW){
            out.touch++;if(aims)out.directed++
            if(delta>0)out.wins++;if(delta<0)out.losses++
            out.raw+=delta;out.absorbed+=Math.min(delta,room)
            if(!out.first)out.first=b.t+1
            last={t:b.t+1,delta,aims,kind:k}
          }else if(k===w.good)out.hitFood++
          out.totalIntake+=delta
          out.spill+=Math.max(0,delta-room)
          b.E=Math.min(100,b.E+delta)
        }
      }
      b.t++;b.E=Math.max(0,b.E)
    }
    if(frames)frames.push(snap(W.sense(w,b),null))

    return {row:{...out,life:b.t,alive:+(b.E>0),end:b.E,estimate:net.v[NEW]},frames}
  }
  // 配平对照。两边均只需转身一步再走两格。0 收益的熟悉物与风险物。
  // 使用 24 的同一控制器，包括没有正目标时的游走及 8% 自发运动。
  function pair(seed,readout,A,history,E,side){
    const b=beliefs(readout,0)
    for(let i=0;i<16;i++){
      b.see(1,0)
      if(history!=='new')b.see(NEW,i%2?A:-A)
    }
    const eye={can:true,objects:[{kind:side<0?NEW:1,seq:'LFF',cost:2.64},
                                {kind:side>0?NEW:1,seq:'RFF',cost:2.64}]}
    const act=W.control(eye,E,b.v.map(x=>x/GAIN),'need',seed,7012)
    return {target:+(act.plan?.kind===NEW),turn:+(act.action===(side<0?'L':'R')),v:b.v[NEW]}
  }
  // 岔路实验，首选 0 放弃、1 直接吃、2 支付绕路费。
  // 单独的线性预测器有三个首选和两条线索下的各两个条件选择。
  // 只从自己执行的动作学习。真线索与假线索调用完全相同的选择器。
  function pick(values,eps,seed,t,lane){
    if(roll(seed,t,lane)<eps)return Math.floor(roll(seed,t,lane+1)*values.length)
    const best=Math.max(...values), ties=[]
    for(let i=0;i<values.length;i++)if(Math.abs(values[i]-best)<1e-9)ties.push(i)
    return ties[Math.floor(roll(seed,t,lane+2)*ties.length)]
  }
  function junction(seed,A,fee,info,details=false){
    const root=[0,0,0],after=[[0,0],[0,0]]
    const rn=[0,0,0],an=[[0,0],[0,0]]
    const polarity=roll(seed,1,710)<.5?1:0
    const train=1600,evalN=256
    let paid=0,eat=0,skip=0,net=0,wins=0,losses=0,signalHits=0,signalEat=0
    const log=details?[]:null
    for(let t=0;t<train+evalN;t++){
      const learn=t<train,eps=learn?.15:0
      const choice=pick(root,eps,seed,t,801)
      // 世界只在首选之后提供线索。训练和评估分处不同时间索引。
      const good=+(roll(seed,t,721)<.5)
      const sign=good?1:-1
      const signal=info==='sham'?+(roll(seed,t,723)<.5):(good^polarity)
      let take=+(choice===1)
      if(choice===2)take=info==='locked'?1:pick(after[signal],eps,seed,t,811)
      const got=take*sign*A
      const gain=got-(choice===2?fee:0)
      if(learn){
        // 支付已为沉没成本。二次选择只学下一步回报，首选学习包含绕路费的净值。
        if(choice===2&&info!=='locked'){
          const q=after[signal]
          q[take]+=(got-q[take])/++an[signal][take]
        }
        root[choice]+=(gain-root[choice])/++rn[choice]
      }else{
        if(choice===2){paid++;signalHits+=+(take===good);signalEat+=take}
        if(choice===1)eat++
        if(choice===0)skip++
        wins+=+(got>0);losses+=+(got<0)
        net+=gain
      }
      if(log)log.push({t:t+1,choice,signal:choice===2?signal:null,take,got,gain,root:root.slice()})
    }
    return {row:{seed,A,fee,info,paid,eat,skip,wins,losses,net,signalHits,signalEat,
       learnedEat:root[1],learnedPeek:root[2],trainingLooks:rn[2]},log}
  }
  return {make,life,beliefs,pair,junction,amount,START_RISK}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=Lab25
