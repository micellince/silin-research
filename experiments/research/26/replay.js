const root=document.getElementById('stakes26')
const el=Object.fromEntries(Array.from(root.querySelectorAll('[data-f]'),x=>[x.dataset.f,x]))
const W=DotWorld,L=Lab26
const names={F:'前进',R:'右转',L:'左转',S:'停留'}
const signed=(x,d=1)=>(x>1e-8?'+':'')+x.toFixed(d).replace(/^-0\.0$/,'0.0')
let onDraw=null
let seed=250001,at=80,timer=0,map,rs,end,cfg,events,next
function reset(t) {
  stop()
  if(el.linked.checked)el.p2.value=el.p.value
  el.p2.disabled=el.linked.checked
  cfg=L.odds(+el.gain.value,+el.loss.value,el.p.value/100,el.p2.value/100)
  el.up.textContent='+'+cfg.win
  el.down.textContent=cfg.loss?'−'+cfg.loss:'0'
  el.prob.textContent=el.p.value+'%'
  el.prob2.textContent=el.p2.value+'%'
  el.switch.textContent=el.linked.checked?'':'第 531 步起切换'
  map=L.make(seed)
  rs=[L.settings.fixed26,cfg].map(s=>L.life(map,s,el.supply.value,true).frames)
  end=Math.max(rs[0].length,rs[1].length)-1
  events=rs[1].filter(f=>f.t===f.last?.t).map(f=>f.t)
  el.range.max=end
  el.seed.textContent='世界 '+seed
  at=Math.min(end,Math.max(0,t??events[0]??60))
  paint()
}
function draw(i,colors) {
  const list=rs[i],frame=list[Math.min(at,list.length-1)],canvas=el['c'+i],c=canvas.getContext('2d')
  const {t,p,d,E,act}=frame
  const px=canvas.getBoundingClientRect().width*Math.min(3,window.devicePixelRatio||1)
  const width=Math.round(px),height=Math.round(px*W.H/W.W)
  const {ink,paper,purple,food,path}=colors
  if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height}
  if(!width)return
  c.setTransform(width/W.W,0,0,height/W.H,0,0)
  c.clearRect(0,0,W.W,W.H)
  const xy=q=>[q%W.W+.5,Math.floor(q/W.W)+.5]
  function rect(x,y,w,h,r,col,a){
    c.beginPath();c.roundRect(x,y,w,h,r);c.globalAlpha=a;c.fillStyle=col;c.fill();c.globalAlpha=1
  }
  function circ(x,y,r,col,a=1){
    c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=col;c.globalAlpha=a;c.fill();c.globalAlpha=1
  }
  rect(0,0,W.W,W.H,0,ink,.036)
  for(let q=0;q<map.wall.length;q++){
    const [x,y]=xy(q)
    if(map.wall[q])rect(x-.486,y-.486,.972,.972,.11,ink,.42)
    else circ(x,y,.041,ink,.19)
  }
  const locate=o=>xy(p+W.D[d]*o.a+W.D[(d+1)%4]*o.b)
  for(const o of frame.eye.visible){
    const [x,y]=locate(o)
    if(!o.wall)rect(x-.488,y-.488,.976,.976,.07,path,.15)
  }
  c.lineCap='round'
  for(let n=Math.max(1,t-39);n<=t;n++){
    c.beginPath();c.moveTo(...xy(list[n-1].p));c.lineTo(...xy(list[n].p))
    c.globalAlpha=.85*(40+n-t)/40;c.lineWidth=.17;c.strokeStyle=path;c.stroke()
  }
  c.globalAlpha=1
  for(const q of frame.active){
    const [x,y]=xy(q),k=map.kinds[q]
    if(k===3){
      circ(x,y,.47,purple,.17);circ(x,y,.31,purple);circ(x-.07,y-.09,.075,paper,.63)
    }else if(k===map.good){
      c.save();c.translate(x,y);c.rotate(Math.PI/4);rect(-.235,-.235,.47,.47,.07,food,1);c.restore()
    }else{circ(x,y,.25,ink,.55);circ(x,y,.147,paper)}
  }
  if(act?.plan){
    c.beginPath();c.arc(...locate(act.plan),.475,0,2*Math.PI);c.strokeStyle=ink;c.lineWidth=.085;c.stroke()
  }
  c.save();c.translate(...xy(p));c.rotate(d*Math.PI/2)
  circ(0,0,.7,path,.22);circ(0,0,.49,paper);circ(0,0,.404,ink)
  if(E>0){
    c.beginPath();c.moveTo(.94,0);c.lineTo(.51,-.28);c.lineTo(.51,.28);c.fillStyle=ink;c.fill();circ(.12,0,.11,paper)
  }else circ(0,0,.27,paper)
  c.restore()
  const goal=act?.plan?.kind
  const target=goal===3?'紫球':goal===map.good?'食物':goal?'无效球':'游走'
  const action=act?(names[act.action]+' · '+target):(E===0?'第 '+t+' 步耗尽':'观察结束')
  el['act'+i].textContent=action
  el['en'+i].textContent=E.toFixed(1)
  el['bar'+i].style.width=E+'%'
  el['cnt'+i].textContent='紫球 '+frame.count+' 次'+(i?' · '+frame.wins+' 赢 '+frame.losses+' 亏':'')
  el['stored'+i].textContent=signed(frame.stored)
  el['v'+i].textContent=t<60?'未出现':(frame.count?signed(frame.values[3],2):'初值 13')
  const h=frame.last
  el['last'+i].textContent=!h?'尚未碰到紫球':('第 '+h.t+' 步 · '+(h.aims?'主动':'路过')+' '+signed(h.delta,0)+' · '+h.before.toFixed(2)+' → '+h.after.toFixed(2)+(h.fatal?' · 耗尽':''))
  canvas.setAttribute('aria-label',(i?'浮动组':'固定组')+'，第 '+t+' 步，'+action)
}
function paint(){
  const colors=Object.fromEntries(['ink','paper','purple','path','food'].map(k=>[k,getComputedStyle(el[k]).color]))
  el.tick.textContent='第 '+at+' / '+end+' 步'
  el.range.value=at
  el.step.disabled=at===end
  el.play.textContent=timer?'暂停':at===end?'重播':'播放'
  next=events.find(t=>t>at)
  el.jump.disabled=!events.length
  el.jump.textContent=next!=null?'浮动组下次碰球':events.length?'回到首次碰球':'未碰紫球'
  const t=Math.min(at,rs[1].length-1)
  const p=L.probability(cfg,rs[1][t].act?t:Math.max(t-1,0))
  el.expected.textContent=signed(L.mean(cfg,p))
  el.note.textContent='浮动组胜率 '+Math.round(p*100)+'% · 能量上限 100'
  draw(0,colors);draw(1,colors)
  if(onDraw)onDraw()
}
const controls=['gain','loss','p','p2']
function save(){
  if(!window.openai?.setWidgetState)return
  const params=Object.fromEntries(controls.map(k=>[k,el[k].valueAsNumber]))
  window.openai.setWidgetState({modelContent:{...params,seed,at,linked:el.linked.checked,supply:el.supply.value},privateContent:null}).catch(()=>{})
}
function hydrate(value){
  const s=value?.modelContent||value||{}
  if(Number.isInteger(s.seed)&&s.seed>=250001&&s.seed<=250512)seed=s.seed
  if(typeof s.linked==='boolean')el.linked.checked=s.linked
  if(['base','buffer','full'].includes(s.supply))el.supply.value=s.supply
  for(const k of controls)if(Number.isInteger(s[k])&&s[k]>=+el[k].min&&s[k]<=+el[k].max&&el[k].valueAsNumber!==s[k])el[k].value=s[k]
  reset(Number.isInteger(s.at)?s.at:at)
}
function stop(){clearInterval(timer);timer=0}
function seek(t){stop();at=Math.max(0,Math.min(t,end));paint()}
el.play.onclick=()=>{
  if(timer){stop();paint();save();return}
  if(at===end)at=0
  timer=setInterval(()=>{at++;if(at>=end){stop();save()}paint()},125)
  paint()
}
el.range.oninput=()=>seek(el.range.valueAsNumber)
el.range.onchange=save
el.step.onclick=()=>{seek(at+1);save()}
el.jump.onclick=()=>{seek(next??events[0]);save()}
el.case.onclick=()=>{
  seed=250017;el.supply.value='base';el.linked.checked=true
  el.gain.value=50;el.loss.value=26;el.p.value=70
  reset(710);save()
}
el.world.onclick=()=>{seed=seed<250512?seed+1:250001;reset();save()}
let scheduled=0
for(const k of controls){
  el[k].oninput=()=>{
    stop()
    if(!scheduled)scheduled=requestAnimationFrame(()=>{scheduled=0;reset(at)})
  }
  el[k].onchange=()=>{reset(at);save()}
}
el.linked.onchange=el.supply.onchange=()=>{reset(at);save()}
window.addEventListener('pagehide',stop)
window.addEventListener('openai:set_globals',e=>{if(e.detail?.globals&&'widgetState' in e.detail.globals)hydrate(e.detail.globals.widgetState)})
hydrate(window.openai?.widgetState)
new ResizeObserver(paint).observe(root)
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',paint)
