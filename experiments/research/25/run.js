'use strict'
const L=require('./lab.js')
const fs=require('node:fs'),path=require('node:path')
const folder=path.join(__dirname,'results')
fs.mkdirSync(folder,{recursive:true})
const summary={},lo=250001,n=512
const rnd=x=>Math.round(x*1e6)/1e6
const sum=(rows,k)=>rows.reduce((s,r)=>s+r[k],0)
function diff(x){
  const mean=x.reduce((s,d)=>s+d,0)/x.length
  const radius=1.96*Math.sqrt(x.reduce((s,d)=>s+(d-mean)**2,0)/((x.length-1)*x.length))
  return {mean:rnd(mean),ci95:[rnd(mean-radius),rnd(mean+radius)]}
}
function write(name,rows){
  const cols=Object.keys(rows[0])
  const csv=[cols.join(','),...rows.map(r=>cols.map(k=>typeof r[k]==='number'?rnd(r[k]):r[k]).join(','))]
  fs.writeFileSync(path.join(folder,name+'.csv'),csv.join('\n')+'\n')
}
function groupBy(rows,fn){
  const by=new Map()
  for(const r of rows){
    const k=fn(r)
    if(!by.has(k))by.set(k,[])
    by.get(k).push(r)
  }
  return by
}
const lifeRows=[],testRows=[],forkRows=[]
for(let seed=lo;seed<lo+n;seed++){
  const w=L.make(seed)
  for(const supply of ['base','buffer','full'])for(const A of [0,2,18])for(const readout of ['sign','net'])
    lifeRows.push(L.life(w,readout,A,supply).row)
  for(const readout of ['sign','net'])for(const E of [25,60,95])for(const history of ['new','balanced'])
    for(const A of [0,2,18])for(const side of [-1,1])
      testRows.push({seed,readout,A,E,history,side,...L.pair(seed,readout,A,history,E,side)})
  for(const A of [2,18])for(const fee of [.5,2,6,10])for(const info of ['use','sham','locked'])
    forkRows.push(L.junction(seed,A,fee,info).row)
}
write('life',lifeRows);write('probe',testRows);write('fork',forkRows)
summary.life={}
for(const [name,rows] of groupBy(lifeRows,r=>[r.supply,r.A,r.readout].join('/'))){
  const p=k=>sum(rows,k)
  summary.life[name]={n:rows.length,meanLife:rnd(p('life')/n),alive:p('alive'),
    accessible:p('visible'),aimed:p('aim'),aimRate:rnd(p('aim')/p('visible')),
    aim60:diff(rows.map(r=>r.early)),touch:p('touch'),targetedContacts:p('directed'),
    wins:p('wins'),losses:p('losses'),raw:p('raw'),absorbed:rnd(p('absorbed')),extra:rnd(p('extra'))}
}
summary.paired={}
for(const supply of ['base','buffer','full'])for(const A of [0,2,18]){
  const sub=lifeRows.filter(r=>r.A===A&&r.supply===supply)
  const first=sub.filter(r=>r.readout==='sign'),other=sub.filter(r=>r.readout==='net')
  summary.paired[supply+'/'+A]={signMinusNetLife:diff(first.map((r,i)=>r.life-other[i].life)),
    signMinusNetEarly:diff(first.map((r,i)=>r.early-other[i].early))}
}
summary.probe={}
for(const [name,rows] of groupBy(testRows,r=>[r.E,r.history,r.A,r.readout].join('/')))
  summary.probe[name]={n:rows.length,turn:rnd(sum(rows,'turn')/rows.length),target:rnd(sum(rows,'target')/rows.length),estimate:rnd(rows[0].v)}
summary.fork={}
for(const [name,rows] of groupBy(forkRows,r=>[r.A,r.fee,r.info].join('/'))){
  const p=k=>sum(rows,k),size=256*n
  summary.fork[name]={n:rows.length,paid:diff(rows.map(r=>r.paid/256)),
    paidMajority:rows.filter(r=>r.paid>128).length,net:diff(rows.map(r=>r.net/256)),
    eat:rnd(p('eat')/size),skip:rnd(p('skip')/size),wins:p('wins'),losses:p('losses'),paidRounds:p('paid')}
}
fs.writeFileSync(path.join(folder,'summary.json'),JSON.stringify(summary,null,2)+'\n')
for(const [name,r] of Object.entries(summary.life))console.log(name,r.meanLife,r.alive,r.aimRate,r.aim60.mean,r.touch,r.targetedContacts)
for(const [name,r] of Object.entries(summary.fork))console.log(name,r.paid.mean,r.net.mean,r.paidMajority)
