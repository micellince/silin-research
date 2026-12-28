// Silin 26. 浏览器回放与批跑共用。24 的地图/感知/控制器不改，估值沿用 25 的 net。
// 世界知道胜率，圆点只看到颜色和自己每次碰到以后的原始剂量。
const Lab26=(()=>{
  'use strict'
  const W=typeof DotWorld!=='undefined'?DotWorld:require('./original24.js')
  const {GAIN,MAX,WAIT,START,D,costs,roll}=W
  const PURPLE=3, FIRST=60, HALF=530
  function odds(win,loss,p,later=p){
    if(![win,loss,p,later].every(Number.isFinite)||win<0||loss<0||p<0||p>1||later<0||later>1)
      throw new RangeError('Invalid energy or win probability')
    return {win,loss,p,later}
  }
  const settings={
    old:odds(2,2,.5),sym:odds(50,50,.5),
    fixed12:odds(12,0,1),half:odds(50,26,.5),big12:odds(50,50,.62),
    fixed26:odds(26,0,1),big26:odds(50,50,.76),
    fixed272:odds(27.2,0,1),main:odds(50,26,.7),high:odds(50,26,.8),
    rise:odds(50,26,.5,.9),fall:odds(50,26,.9,.5)
  }
  // t 是已经走完的步数，t=530 的决策对应第 531 次动作。
  const probability=(s,t)=>t<HALF?s.p:s.later
  const payout=(s,u,t)=>u<probability(s,t)?s.win:-s.loss
  const amount=(seed,t,q,s)=>payout(s,roll(seed,t,100+q),t)
  const mean=(s,p=s.p)=>p*s.win-(1-p)*s.loss
  // 供观察者比较两颗同路费的球。E 为抵达时的能量，死亡单列。
  function compare(s,E,p=s.p){
    const pos=Math.min(s.win,100-E),neg=Math.min(s.loss,E)
    return {raw:mean(s,p),positive:pos,negative:neg,stored:p*pos-(1-p)*neg,
      ordinary:Math.min(GAIN,100-E),fatal:E<=s.loss?1-p:0}
  }
  function make(seed) {
    const w=W.create(seed,12)
    w.purple=w.sites.slice(18)
    for(const q of w.purple)w.kinds[q]=PURPLE
    return w
  }
  function beliefs(){
    const n=[0,1,1,1],v=[0,13,13,13]
    return {v,see(k,delta){v[k]+=(delta-v[k])/++n[k]}}
  }
  const act=(eye,E,v,seed,t)=>W.control(eye,E,v.map(x=>x/GAIN),'need',seed,t)
  function life(w,s,supply='base',trace=false) {
    const b={p:w.start,d:w.orient,E:START,t:0,ready:new Int32Array(W.W*W.H)}
    for(const q of w.purple)b.ready[q]=FIRST
    const net=beliefs(), frames=trace?[]:null
    const out={seed:w.seed,supply,visible:0,aim:0,both:0,choosePurple:0,chooseFood:0,
      touch:0,directed:0,wins:0,losses:0,raw:0,stored:0,overflow:0,fatal:0,
      first:0,firstDose:0,firstFatal:0,revisit:0,hitFood:0,foodStored:0,extra:0,spent:0,
      floor:0,lateTouch:0,lateRaw:0,lateVisible:0,lateAim:0,alive530:0}
    let last=null
    function snap(eye,act){
      return {t:b.t,p:b.p,d:b.d,E:b.E,active:w.sites.filter(q=>b.ready[q]<=b.t),
        act,last,eye,values:net.v.slice(),count:out.touch,wins:out.wins,losses:out.losses,
        aim:out.aim,raw:out.raw,stored:out.stored}
    }
    while(b.E>0&&b.t<MAX){
      const add=Math.min(100-b.E,supply==='full'?100:supply==='buffer'?.6:0)
      out.extra+=add;b.E+=add
      const eye=W.sense(w,b),choice=act(eye,b.E,net.v,w.seed,b.t)
      if(frames)frames.push(snap(eye,choice))
      const late=b.t>=HALF,aims=choice.plan?.kind===PURPLE
      if(b.t===HALF)out.alive530=1
      if(eye.objects.some(o=>o.kind===PURPLE&&o.seq)){
        out.visible++;if(late)out.lateVisible++
        // good 仅用于事后标记，两种球都有路可走时，仍可能游走或选无效球。
        if(eye.objects.some(o=>o.kind===w.good&&o.seq)){
          out.both++
          if(aims)out.choosePurple++
          if(choice.plan?.kind===w.good)out.chooseFood++
        }
      }
      if(aims){out.aim++;if(late)out.lateAim++}
      const a=choice.action
      b.E-=costs[a];out.spent+=costs[a]
      if(a==='L'||a==='R')b.d=(b.d+(a==='L'?3:1))%4
      if(a==='F'&&eye.can){
        b.p+=D[b.d]
        const k=w.kinds[b.p]
        if(k&&b.t>=b.ready[b.p]){
          const delta=k===PURPLE?amount(w.seed,b.t,b.p,s):k===w.good?GAIN:0
          b.ready[b.p]=b.t+1+WAIT
          net.see(k,delta)
          // 保留第 25 轮“先扣行动费，同一步吃到再判定死亡”的次序。
          // 统计时把负的到达余额单独记入 floor，免把行动耗尽算成亏球致死。
          const before=Math.max(0,b.E)
          if(b.E<0)out.floor-=b.E
          b.E=Math.max(0,Math.min(100,b.E+delta))
          const stored=b.E-before
          if(k===PURPLE){
            out.touch++;if(aims)out.directed++
            if(delta>0)out.wins++;if(delta<0)out.losses++
            out.raw+=delta;out.stored+=stored
            out.overflow+=Math.max(0,before+delta-100)
            const fatal=+(delta<0&&before>0&&b.E===0)
            out.fatal+=fatal
            if(late){out.lateTouch++;out.lateRaw+=delta}
            if(!out.first){out.first=b.t+1;out.firstDose=delta;out.firstFatal=fatal}
            else if(aims)out.revisit=1
            last={t:b.t+1,delta,stored,before,after:b.E,fatal,aims}
          }else if(k===w.good){out.hitFood++;out.foodStored+=stored}
        }
      }
      if(b.E<0)out.floor-=b.E
      b.t++;b.E=Math.max(0,b.E)
    }
    if(frames)frames.push(snap(W.sense(w,b),null))
    return {row:{...out,life:b.t,alive:+(b.E>0),end:b.E,estimate:net.v[PURPLE]},frames}
  }
  // 独立的受控二选一。普通球估值固定为 26。紫球事先接触 n 次，保留 13 初值。
  // 训练经历与两边位置无关。两个镜像用同一组动作随机数，不作为两个独立个体。
  function probe(seed,s,n){
    if(s.p!==s.later)throw new Error('The fork uses stationary odds')
    const net=beliefs()
    net.v[1]=GAIN
    for(let i=0;i<n;i++)net.see(PURPLE,payout(s,roll(seed,i,2100),0))
    let purple=0,food=0
    for(const side of [0,1]){
      const eye={can:true,objects:[{kind:side?1:PURPLE,seq:'LFF',cost:2.64},
        {kind:side?PURPLE:1,seq:'RFF',cost:2.64}]}
      const chosen=act(eye,40,net.v,seed,7012).plan?.kind
      purple+=+(chosen===PURPLE);food+=+(chosen===1)
    }
    return {seed,n,estimate:net.v[PURPLE],purple:purple/2,food:food/2}
  }
  return {settings,odds,mean,compare,probability,amount,payout,make,life,probe,FIRST,HALF}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=Lab26
