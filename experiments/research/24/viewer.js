const root=document.getElementById('dot-lab-24')
const el=Object.fromEntries(Array.from(root.querySelectorAll('[data-u]'),x=>[x.dataset.u,x]))
const label={L:'左转',R:'右转',F:'前进',S:'停留'}
const symbol=['','◆ A','◉ B'],N=DotWorld
let map,episode,at=345,timer=0,condition='flip',seed=240001
let selections=new Set(Array.from(el.mode.options,o=>o.value))
const saved=()=>({modelContent:{seed,condition,step:at},privateContent:{speed:el.speed.value}})
function persist(){
  if(window.openai?.setWidgetState)window.openai.setWidgetState(saved()).catch(()=>{})
}
function restore(state){
  stop()
  const s=state?.modelContent||state||{}
  if(Number.isInteger(s.seed)&&s.seed>=240001&&s.seed<=240512)seed=s.seed
  if(selections.has(s.condition))condition=s.condition
  const speed=state?.privateContent?.speed
  if(['2','6','24'].includes(speed))el.speed.value=speed
  load(Number.isInteger(s.step)?s.step:at)
}
function load(t){
  if(el.seed.valueAsNumber!==seed)el.seed.value=seed
  el.mode.value=condition
  const swap=condition==='flip'||condition==='freeze'
  map=N.create(seed)
  episode=N.run(map,swap?'need':condition,{trace:true,flip:swap?300:undefined,freeze:condition==='freeze'?300:undefined})
  el.range.max=episode.life
  at=Math.max(0,Math.min(episode.life,t))
  paint()
}
function field(canvas,f,local){
  const c=canvas.getContext('2d')
  const ink=getComputedStyle(el.ink).color,bg=getComputedStyle(el.bg).color
  const colors=[null,...[1,2,3].map(k=>getComputedStyle(el['c'+k]).color)]
  const series=i=>colors[i]
  const width=canvas.getBoundingClientRect().width,cols=local?11:25,rows=local?6:17
  if(!width)return
  const size=width/cols,res=Math.max(1,Math.min(3,window.devicePixelRatio||1))
  const cw=Math.round(width*res),ch=Math.round(rows*size*res)
  if(canvas.width!==cw)canvas.width=cw
  if(canvas.height!==ch)canvas.height=ch
  c.setTransform(canvas.width/cols,0,0,canvas.height/rows,0,0)
  c.clearRect(0,0,cols,rows)
  function box(x,y,w,h,r,col,alpha=1){
    c.fillStyle=col;c.globalAlpha=alpha;c.beginPath();c.roundRect(x,y,w,h,r);c.fill();c.globalAlpha=1
  }
  function circle(x,y,r,col,alpha=1){
    c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=col;c.globalAlpha=alpha;c.fill();c.globalAlpha=1
  }
  function tile(x,y,k){
    const color=series(k)
    circle(x,y,.48,color,.11)
    if(k===1){
      c.save();c.translate(x,y);c.rotate(Math.PI/4);box(-.235,-.235,.47,.47,.07,color);c.restore()
    }else{
      circle(x,y,.31,color);circle(x,y,.155,bg)
    }
  }
  const xy=q=>[q%25+.5,Math.floor(q/25)+.5]
  const offset=(a,b)=>f.p+a*N.D[f.d]+b*N.D[(f.d+1)%4]
  const position=(a,b)=>local?[5.5+b,5.5-a]:xy(offset(a,b))
  const wall=(x,y)=>box(x-.482,y-.482,.964,.964,.12,ink,.48)
  box(0,0,cols,rows,0,ink,.032)
  if(!local)for(let q=0;q<map.wall.length;q++){
    const [x,y]=xy(q)
    if(map.wall[q])wall(x,y)
    else circle(x,y,.046,ink,.18)
  }
  for(const item of f.eye.visible){
    const [x,y]=position(item.a,item.b)
    if(item.wall){if(local)wall(x,y)}
    else box(x-.496,y-.496,.992,.992,.07,series(3),local?.155:.12)
  }
  if(!local){
    c.strokeStyle=series(3);c.lineWidth=.15;c.lineCap='round';c.lineJoin='round'
    for(let j=Math.max(1,at-42);j<=at;j++){
      c.globalAlpha=.82*(j-at+43)/43
      c.beginPath();c.moveTo(...xy(episode.frames[j-1].p));c.lineTo(...xy(episode.frames[j].p));c.stroke()
    }
    c.globalAlpha=1
    for(const q of f.active)tile(...xy(q),map.kinds[q])
  }else for(const o of f.eye.objects)tile(...position(o.a,o.b),o.kind)
  if(f.act?.plan){
    const target=f.act.plan
    const [x,y]=position(target.a,target.b)
    c.strokeStyle=ink;c.lineWidth=.065;c.beginPath();c.arc(x,y,.46,0,2*Math.PI);c.stroke()
  }
  const [x,y]=position(0,0)
  c.save();c.translate(x,y);c.rotate(local?-Math.PI/2:f.d*Math.PI/2)
  circle(0,0,.73,series(3),.17);circle(0,0,.46,bg);circle(0,0,.38,ink)
  if(f.E>0){
    c.beginPath();c.moveTo(.86,0);c.lineTo(.49,-.23);c.lineTo(.49,.23);c.fillStyle=ink;c.fill()
    circle(.125,0,.106,bg)
  }else circle(0,0,.27,bg)
  c.restore()
}
function paint(){
  const f=episode.frames[at],swap=condition==='flip'||condition==='freeze'
  el.range.value=at
  el.time.textContent='第 '+at+' 步'
  el.truth.textContent='当前补能物  '+symbol[f.good]
  el.until.textContent=swap?(at<300?'第 300 步后交换 A / B':'已交换 '+(at-300)+' 步'):'补能信号不变'
  el.prev.disabled=at===0
  el.nextStep.disabled=at===episode.life
  el.play.textContent=timer?'暂停':at===episode.life?'重播':'播放'
  el.meals.textContent=f.n+' / '+f.count
  el.energy.textContent=f.E.toFixed(1)
  el.battery.style.width=f.E+'%'
  el.battery.style.background=f.E<20?'var(--orange)':'var(--foreground)'
  for(const k of [1,2]){
    el['m'+k].style.width=f.scores[k]*100+'%'
    el['p'+k].textContent=(f.scores[k]*100).toFixed(1)+'%'
  }
  let i=at
  while(i>0&&!episode.frames[i].event)i--
  const ev=episode.frames[i].event
  el.event.textContent=i?i+' 步 · '+symbol[Math.abs(ev)]+(ev>0?' 补能':' 无效'):'尚无'
  el.go.textContent=condition==='blind'||condition==='wander'?'预测不参与行动':condition==='reversed'?'交换两种预测值':condition==='freeze'&&at>=300?'经验已冻结':'持续学习'
  el.next.textContent=f.act?label[f.act.action]+(f.act.plan?' · 趋向 '+symbol[f.act.plan.kind]:' · 游走'):f.E?'观察结束':'能量耗尽'
  el.world.setAttribute('aria-label','第'+at+'步，朝'+['右','下','左','上'][f.d]+'，地图上还有'+f.active.length+'个信号')
  el.eye.setAttribute('aria-label','视野内信号 '+(f.eye.objects.map(o=>symbol[o.kind]).join('，')||'无'))
  field(el.world,f,false);field(el.eye,f,true)
}
function stop(){clearInterval(timer);timer=0;el.detail.setAttribute('aria-live','polite')}
function play(){
  if(at===episode.life)at=0
  el.detail.setAttribute('aria-live','off')
  timer=setInterval(()=>{
    at=Math.min(at+1,episode.life)
    if(at===episode.life){stop();persist()}
    paint()
  },1000/Number(el.speed.value))
  paint()
}
function seek(t){stop();at=Math.max(0,Math.min(episode.life,t));paint()}
el.play.onclick=()=>{if(timer){stop();paint();persist()}else play()}
el.range.oninput=()=>seek(el.range.valueAsNumber)
el.range.onchange=persist
el.prev.onclick=()=>{seek(at-1);persist()}
el.nextStep.onclick=()=>{seek(at+1);persist()}
el.mode.onchange=()=>{stop();condition=el.mode.value;load(at);if(at===episode.life&&condition!=='freeze'&&condition!=='flip')seek(0);persist()}
el.seed.onchange=()=>{
  if(!el.seed.checkValidity()||!el.seed.value){el.seed.value=seed;return}
  stop();seed=el.seed.valueAsNumber;load(0);persist()
}
el.speed.onchange=()=>{if(timer){stop();play()}else persist()}
window.addEventListener('openai:set_globals',e=>{if(!timer&&e.detail?.globals?.widgetState)restore(e.detail.globals.widgetState)})
window.addEventListener('pagehide',stop)
restore(window.openai?.widgetState)
new ResizeObserver(()=>paint()).observe(root)
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',paint)
