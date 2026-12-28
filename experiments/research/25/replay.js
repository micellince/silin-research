const root=document.getElementById('d25')
const el=Object.fromEntries(Array.from(root.querySelectorAll('[data-f]'),x=>[x.dataset.f,x]))
const W=DotWorld,L=Lab25
const names={F:'前进',R:'右转',L:'左转',S:'停留'}
let seed=250001,at=235,timer=0,map,rs,split,end
function reset(t) {
  stop()
  map=L.make(seed)
  const sham=el.stake.value==='sham',A=sham?2:+el.stake.value
  rs=['sign','net'].map(key=>L.life(map,key,A,el.supply.value,true,sham).frames)
  end=Math.max(rs[0].length,rs[1].length)-1
  const common=Math.min(rs[0].length,rs[1].length)-1
  split=rs[0].findIndex((f,i)=>i<common&&f.act.action!==rs[1][i].act.action)
  el.range.max=end
  el.seed.textContent='世界 '+seed
  el.jump.disabled=split<0
  el.split.textContent=split<0?'共同存活期动作一致':'第 '+split+' 步后首次分岔'
  at=Math.min(end,Math.max(0,t==null?(split<0?60:split):t))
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
  el['raw'+i].textContent=(frame.raw>0?'+':'')+frame.raw
  el['cnt'+i].textContent=frame.count+' 次'
  el['v'+i].textContent=t<60?'未出现':frame.values[3].toFixed(2)
  canvas.setAttribute('aria-label',(i?'记录实际增减':'只记是否补能')+'，第 '+t+' 步，'+action)
}
function paint(){
  const palette=Object.fromEntries(['ink','paper','purple','path','food'].map(k=>[k,getComputedStyle(el[k]).color]))
  el.tick.textContent='第 '+at+' / '+end+' 步'
  el.range.value=at
  el.step.disabled=at===end
  el.play.textContent=timer?'暂停':at===end?'重播':'播放'
  draw(0,palette);draw(1,palette)
}
function save(){
  if(window.openai?.setWidgetState)window.openai.setWidgetState({modelContent:{seed,at,stake:el.stake.value,supply:el.supply.value},privateContent:null}).catch(()=>{})
}
function hydrate(value){
  const s=value?.modelContent||value||{}
  if(Number.isInteger(s.seed)&&s.seed>=250001&&s.seed<=250512)seed=s.seed
  for(const key of ['stake','supply'])if(Array.from(el[key].options).some(o=>o.value===s[key]))el[key].value=s[key]
  reset(Number.isInteger(s.at)?s.at:at)
}
function stop(){clearInterval(timer);timer=0}
function seek(t){stop();at=Math.max(0,Math.min(t,end));paint()}
el.play.onclick=()=>{
  if(timer){stop();paint();save();return}
  if(at===end)at=0
  timer=setInterval(()=>{at++;if(at>=end){stop();save()}paint()},140)
  paint()
}
el.range.oninput=()=>seek(el.range.valueAsNumber)
el.range.onchange=save
el.step.onclick=()=>{seek(at+1);save()}
el.jump.onclick=()=>{seek(split);save()}
el.world.onclick=()=>{seed=seed<250512?seed+1:250001;reset();save()}
el.stake.onchange=el.supply.onchange=()=>{reset();save()}
window.addEventListener('pagehide',stop)
window.addEventListener('openai:set_globals',e=>{if(!timer&&e.detail?.globals?.widgetState)hydrate(e.detail.globals.widgetState)})
hydrate(window.openai?.widgetState)
new ResizeObserver(paint).observe(root)
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',paint)
