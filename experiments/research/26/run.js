'use strict'
const fs=require('node:fs'),path=require('node:path'),L=require('./lab.js')
const folder=path.resolve(process.argv[2]||path.join(__dirname,'results'))
fs.mkdirSync(folder,{recursive:true})
const lo=250001,N=512,scenarios=Object.entries(L.settings)
const round=x=>Math.round(x*1e6)/1e6
const sum=(rows,k)=>rows.reduce((s,r)=>s+r[k],0)
const ratio=(x,y)=>y?round(x/y):null
const supplies=['base','buffer','full']
function diff(x){
  const m=x.reduce((s,d)=>s+d,0)/x.length
  const r=1.96*Math.sqrt(x.reduce((s,d)=>s+(d-m)**2,0)/((x.length-1)*x.length))
  return {mean:round(m),ci95:[round(m-r),round(m+r)]}
}
function write(name,rows){
  const cols=Object.keys(rows[0])
  const csv=[cols.join(','),...rows.map(r=>cols.map(k=>typeof r[k]==='number'?round(r[k]):r[k]).join(','))]
  fs.writeFileSync(path.join(folder,name+'.csv'),csv.join('\n')+'\n')
}
const groups={},forks={}
for(let seed=lo;seed<lo+N;seed++){
  const w=L.make(seed)
  for(const [id,s] of scenarios){
    for(const supply of supplies){
      const key=supply+'/'+id
      const group=groups[key]??=[]
      group.push({id,...s,...L.life(w,s,supply).row})
    }
    if(s.p===s.later)for(const n of [1,5,20,100]){
      const group=forks[id+'/'+n]??=[]
      group.push({id,...L.probe(seed,s,n)})
    }
  }
}
write('life',Object.values(groups).flat())
write('probe',Object.values(forks).flat())
const summary={settings:L.settings,life:{},paired:{},probes:{}}
for(const [key,rows] of Object.entries(groups)){
  const g=k=>sum(rows,k)
  function again(sign){
    const hit=rows.filter(r=>Math.sign(r.firstDose)===sign)
    const surv=hit.filter(r=>r.life>r.first||r.alive)
    return {hit:hit.length,survived:surv.length,revisit:sum(surv,'revisit')}
  }
  summary.life[key]={n:N,alive:g('alive'),life:round(g('life')/N),aim:g('aim'),visible:g('visible'),aimRate:ratio(g('aim'),g('visible')),
    both:g('both'),choosePurple:g('choosePurple'),chooseFood:g('chooseFood'),bothRate:ratio(g('choosePurple'),g('both')),
    touch:g('touch'),directed:g('directed'),wins:g('wins'),losses:g('losses'),fatal:g('fatal'),
    raw:round(g('raw')),stored:round(g('stored')),overflow:round(g('overflow')),hitFood:g('hitFood'),
    alive530:g('alive530'),lateContact:g('lateTouch'),lateRaw:round(g('lateRaw')),lateAimRate:ratio(g('lateAim'),g('lateVisible')),
    firstWin:again(1),firstLoss:again(-1)}
}
for(const [key,rows] of Object.entries(forks)){
  summary.probes[key]={n:rows.length,purple:round(sum(rows,'purple')/N),food:round(sum(rows,'food')/N),
    conditional:ratio(sum(rows,'purple'),sum(rows,'purple')+sum(rows,'food'))}
}
for(const supply of supplies)for(const [a,b] of [
  ['sym','old'],['main','old'],['half','sym'],['main','half'],['main','fixed26'],['main','fixed272'],
  ['big26','fixed26'],['half','fixed12'],['big12','half'],['high','main'],['fall','rise'],['rise','main'],['fall','main']
]){
  const x=groups[supply+'/'+a],y=groups[supply+'/'+b]
  const sub=k=>diff(x.map((r,i)=>r[k]-y[i][k]))
  summary.paired[supply+'/'+a+'-'+b]={life:sub('life'),alive:sub('alive')}
}
fs.writeFileSync(path.join(folder,'summary.json'),JSON.stringify(summary,null,2)+'\n')
console.log('condition   meanSteps survivors purpleDeaths  aimRate  bothRate  touches')
for(const [k,v] of Object.entries(summary.life))if(k.startsWith('base/'))console.log(k,v.life,v.alive,v.fatal,v.aimRate,v.bothRate,v.touch)
