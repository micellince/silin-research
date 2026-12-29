// Silin 24 · 小圆点。浏览器和 Node 运行同一份物理、学习和决策代码。
// 每个世界的地图和复生位置固定。动作与外观随机数永远分流，避免分支改变后续抽样。
const DotWorld = (() => {
  'use strict'
  const W=25,H=17,N=W*H, D=[1,W,-1,-W], MAX=1000, START=72, GAIN=26, WAIT=90, RANGE=5
  const costs={F:1,L:.64,R:.64,S:.4}, modes=['wander','blind','always','steady','need','reversed']
  const clamp=x=>Math.max(0,Math.min(1,x))
  function mix(x){
    x=Math.imul(x^(x>>>16),0x7feb352d)
    x=Math.imul(x^(x>>>15),0x846ca68b)
    return (x^(x>>>16))>>>0
  }
  function roll(seed,t,k){return mix(seed+Math.imul(t+1,0x9e3779b1)+Math.imul(k,0x85ebca77))/4294967296}
  function create(seed,density=9){
    const wall=new Uint8Array(N), kinds=new Uint8Array(N)
    let n=0
    const int=max=>Math.floor(roll(seed,n++,19)*max)
    for(let i=0;i<N;i++)wall[i]=+(i%W===0||i%W===W-1||i<W||i>=N-W)
    // 分散的小型隔墙。只接受仍连通、出生点仍开放的布局。
    const start=(N-1)/2
    for(let i=0;i<12;i++){
      const len=2+int(4),step=int(2)?W:1
      const y=2+int(H-4-(step===W?len-1:0)), x=2+int(W-4-(step===1?len-1:0))
      const line=Array.from({length:len},(_,j)=>y*W+x+j*step)
      if(line.some(p=>p===start||wall[p]||D.some(d=>wall[p+d])))continue
      for(const p of line)wall[p]=1
      const seen=new Set([start])
      for(const p of seen)for(const d of D)if(!wall[p+d])seen.add(p+d)
      if(seen.size+wall.reduce((a,b)=>a+b,0)!==N)for(const p of line)wall[p]=0
    }
    const cells=[]
    for(let i=0;i<N;i++)if(!wall[i]&&i!==start)cells.push(i)
    // 前缀相同，密度变化仅增删最后几对信号，既有位置和颜色保持不变。
    const sites=[]
    for(let i=0;i<density*2;i++){
      const p=cells.splice(int(cells.length),1)[0]; sites.push(p); kinds[p]=1+i%2
    }
    return {seed,wall,kinds,sites,start,orient:Math.floor(4*roll(seed,0,7)),good:1+Math.floor(2*roll(seed,0,8)),cache:[]}
  }
  // 相对位置。用格子中心连线判遮挡；正穿墙角时检查两侧格，任何一侧有墙都挡住。
  const rays=[]
  for(let a=0;a<=RANGE;a++)for(let b=-RANGE;b<=RANGE;b++){
    if(a*a+b*b>RANGE*RANGE||(!a&&!b))continue
    let x=0,y=0,blocks=[],u=Math.abs(b),s=Math.sign(b)
    while(x<a||y<u){
      const l=(2*x+1)*u, r=(2*y+1)*a
      if(l===r){blocks.push([x+1,y*s],[x,(y+1)*s]);x++;y++}
      else if(l<r)x++
      else y++
      if(x!==a||y!==u)blocks.push([x,y*s])
    }
    rays.push({a,b,blocks})
  }
  // 把全图封在传感器后。控制器只接收局部坐标、是否有墙和当前可见的外观。
  // 预先算好同一姿势下不随时间改变的射线和两种直角走法。
  function geometry(w,p,d){
    const key=p*4+d
    if(w.cache[key])return w.cache[key]
    const f=D[d],r=D[(d+1)%4],visible=[],open=new Set(),contacts=[]
    for(const {a,b,blocks} of rays){
      const q=p+a*f+b*r
      if(blocks.some(([i,j])=>w.wall[p+i*f+j*r]))continue
      visible.push({a,b,wall:!!w.wall[q]})
      if(!w.wall[q])open.add(q)
    }
    for(const {a,b,wall} of visible){
      if(wall)continue
      const q=p+a*f+b*r
      if(!w.kinds[q])continue
      const across=Math.abs(b), turn=b>0?'R':'L',back=b>0?'L':'R'
      const paths=[]
      // 接下来几步是身体运动的显式先验，不把导航说成学出来的。
      function route(seq){
        let dir=d,at=p,cost=0;const via=[]
        for(const action of seq){
          cost+=costs[action]
          if(action==='F'){
            at+=D[dir]
            if(!open.has(at))return
            if(at!==q&&w.kinds[at])via.push(at)
          }else dir=(dir+(action==='L'?3:1))%4
        }
        paths.push({seq,cost,via})
      }
      if(!b)route('F'.repeat(a))
      else{
        route('F'.repeat(a)+turn+'F'.repeat(across))
        if(a)route(turn+'F'.repeat(across)+back+'F'.repeat(a))
      }
      contacts.push({q,a,b,kind:w.kinds[q],paths})
    }
    return w.cache[key]={visible,contacts,can:!w.wall[p+f]}
  }
  function sense(w,body){
    const g=geometry(w,body.p,body.d),objects=[]
    for(const c of g.contacts)if(body.ready[c.q]<=body.t){
      const path=c.paths.find(x=>x.via.every(q=>body.ready[q]>body.t))
      objects.push({a:c.a,b:c.b,kind:c.kind,seq:path?path.seq:'',cost:path?path.cost:Infinity})
    }
    return {can:g.can,visible:g.visible,objects}
  }
  // 2 → 4 → 1。两种外观为 one-hot。输出是一次接触能产生正补能的估计，
  // 两色初值严格相同。镜像初始化只是为了让颜色置换实验没有权重先验差异。
  function brain(){
    const w=[.86,-.86,0,0, 0,0,.86,-.86, 0,0,0,0, 0,0,0,0, 0]
    const h=new Float64Array(4)
    function predict(k){
      let z=w[16]
      for(let j=0;j<4;j++){
        h[j]=Math.tanh(w[4*(k-1)+j]+w[8+j])
        z+=w[12+j]*h[j]
      }
      return 1/(1+Math.exp(-z))
    }
    const scores=[0,.5,.5]
    function learn(k,got){
      // 二元交叉熵对 logit 的梯度。只在碰到信号以后，读取实际能量差进行一次更新。
      const delta=.90*(+got-predict(k))
      for(let j=0;j<4;j++){
        const t=delta*w[12+j]*(1-h[j]*h[j])
        w[12+j]+=delta*h[j]; w[4*(k-1)+j]+=t; w[8+j]+=t
      }
      w[16]+=delta*.12
      scores[1]=predict(1); scores[2]=predict(2)
    }
    return {w,scores,learn}
  }
  // 控制器不持有世界、绝对位置、真值、复生时间或完整地图。每步重新观察。
  // 没有补能偏好时仍会自主游走；将可见信号带来的期望收益与运动额外开销比较。
  function decide(eye,E,scores,mode,r0,r1,r2){
    const H=mode==='always'?1:mode==='wander'?0:mode==='steady'?.35:clamp((86-E)/40)
    let best=0,pick=null,ties=0
    for(const o of eye.objects){
      if(!o.seq)continue
      const estimate=mode==='blind'?.5:scores[mode==='reversed'?3-o.kind:o.kind]
      const value=H*GAIN*estimate-o.cost
      if(value>best){best=value;pick=o;ties=1}
      else if(value===best&&value>0&&r2<1/(++ties))pick=o
    }
    if(pick&&r0>=.08)return {action:pick.seq[0],plan:pick,H}
    // 始终留 8% 自发运动，避免一次错误永久阻断所有接触。
    const action=r1<.12?'S':eye.can&&r1<.72?'F':r1<(eye.can?.86:.56)?'L':'R'
    return {action,plan:null,H}
  }
  function control(eye,E,scores,mode,seed,t){
    return decide(eye,E,scores,mode,roll(seed,t,0),roll(seed,t,1),roll(seed,t,2))
  }
  function run(w,mode,opts={}){
    const seed=w.seed,b={p:w.start,d:w.orient,E:START,ready:new Int32Array(N),t:0}
    const net=brain(),frames=opts.trace?[]:null,food=opts.good??w.good,limit=opts.limit??MAX
    let count=0,good=0,waste=0,first=0,switched=0,after=0,winsAfter=0,onset=null,cost=0
    let event=0
    const snapshot=(eye,act)=>({p:b.p,d:b.d,t:b.t,E:b.E,n:good,count,event,
      scores:net.scores.slice(),active:w.sites.filter(q=>b.ready[q]<=b.t),
      eye,act,good:opts.flip!==undefined&&b.t>=opts.flip?3-food:food})
    while(b.t<limit&&b.E>0){
      if(b.t===opts.flip)onset={E:b.E,p:b.p,d:b.d,n:good,scores:net.scores.slice()}
      const effective=b.t>=opts.flip?3-food:food
      const eye=sense(w,b),act=control(eye,b.E,net.scores,mode,seed,b.t)
      if(frames)frames.push(snapshot(eye,act))
      const a=act.action,prev=b.E
      b.E-=costs[a];cost+=costs[a]
      event=0
      if(a==='L'||a==='R')b.d=(b.d+(a==='L'?3:1))%4
      if(a==='F'&&eye.can){
        b.p+=D[b.d]
        const k=w.kinds[b.p]
        if(k&&b.t>=b.ready[b.p]){
          count++;b.ready[b.p]=b.t+1+WAIT
          if(k===effective){
            good++; if(!first)first=b.t+1
            waste+=Math.max(0,b.E+GAIN-100)
            b.E=Math.min(100,b.E+GAIN)
          }
          if(b.t>=opts.flip){after++;if(k===effective)winsAfter++}
          const arrived=b.E>prev-costs[a]+1e-9 // 与扣除运动开销后的读数比，满能量时也能识别补充。
          event=arrived?k:-k
          if(!(b.t>=opts.freeze))net.learn(k,arrived)
        }
      }
      b.t++;b.E=Math.max(0,b.E)
      if(onset&&!switched&&net.scores[3-food]>net.scores[food])switched=b.t-opts.flip
    }
    if(frames)frames.push(snapshot(sense(w,b),null))
    return {seed,mode,life:b.t,alive:b.E>0?1:0,E:b.E,count,good,first,waste,cost,
            scores:net.scores.slice(),onset,after,winsAfter,switched,frames}
  }
  return {W,H,D,MAX,START,GAIN,WAIT,RANGE,modes,costs,mix,roll,create,brain,geometry,sense,decide,control,run}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=DotWorld
