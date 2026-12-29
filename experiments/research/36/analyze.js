// 各家系互相独立，统计重抽单位为家系，绝不把它走过的每一步当作独立实验。
'use strict'
const fs=require('node:fs'),{read}=require('./batch'),{N,G,groups}=require('./family')
const {roll}=require('./base/original24'),{seeds}=require('./core')
const sum=a=>a.reduce((s,x)=>s+x,0),avg=a=>a.length?sum(a)/a.length:null
const ntrue=(a,f)=>a.filter(f).length
const alive=(l,g=G,t=26)=>l.history.slice(0,g).every(x=>x.e>=t)
const rows=Array.from({length:N},(_,i)=>read(i))
const names=Object.keys(groups), R=4000
function band(a){
  if(a.length<2)return null
  const v=[]
  for(let k=0;k<R;k++){
    let total=0
    for(let i=0;i<a.length;i++)total+=a[Math.floor(roll(36001819,k,i)*a.length)]
    v.push(total/a.length)
  }
  v.sort((a,b)=>a-b)
  return {mean:avg(a),lo:v[Math.floor(.025*R)],hi:v[Math.ceil(.975*R)-1]}
}
function evalset(a,name,hazard){
  if(!a.length)return null
  const idx=hazard?[2,3]:[0,1],q=a.map(r=>idx.map(k=>r.tests[k]))
  const flat=q.flat()
  const got=t=>+(t[name].e>=26),had=t=>+(t.ancestor.e>=26)
  const sub=f=>q.map(t=>avg(t.map(f)))
  return {families:a.length,n:flat.length,pass:sum(flat.map(got)),base:sum(flat.map(had)),
    gain:ntrue(flat,t=>got(t)>had(t)),loss:ntrue(flat,t=>got(t)<had(t)),
    rateDiff:band(sub(t=>got(t)-had(t))),energyDiff:band(sub(t=>t[name].e-t.ancestor.e)),
    energy:avg(flat.map(t=>t[name].e)),ancestorEnergy:avg(flat.map(t=>t.ancestor.e)),
    risk:avg(flat.map(t=>t[name].risk)),ancestorRisk:avg(flat.map(t=>t.ancestor.risk)),
    probeChanged:sum(flat.map(t=>t[name].different)),probeN:sum(flat.map(t=>t[name].seen)),
    sameSignature:ntrue(flat,t=>t[name].sig===t.ancestor.sig),
    probeMAE:avg(flat.map(t=>t[name].probe))}
}
const out={N,G,repeats:R,lives:N*(G*names.length+4*(1+names.length)),training:0,byGroup:{}}
const lines=['group,g,enter,children26,remain52,all_pass26,all_final_energy,all_error_MAE,all_depletions,all_purple']
for(const name of names){
  const list=rows.map(r=>r.lines[name])
  const survivors=rows.filter(r=>alive(r.lines[name]))
  const unfav=rows.filter(r=>!alive(r.lines[name]))
  const levels=[26,52].map(gate=>Array.from({length:G+1},(_,i)=>ntrue(list,a=>alive(a,i,gate))))
  const rates=[],changes=[]
  let hidden=0
  for(let g=0;g<G;g++){
    const a=list.map(l=>l.history[g]),pass=ntrue(a,x=>x.e>=26)
    const entered=list.filter(l=>alive(l,g)),children=levels[0][g+1]
    out.training+=sum(a.map(x=>x.updates))
    hidden+=ntrue(a,x=>x.e>=26&&x.e<52)
    rates.push(pass/N)
    lines.push([name,g,entered.length,children,levels[1][g+1],pass,...['e','mae','empty','risk'].map(k=>avg(a.map(x=>x[k])).toFixed(5))].join(','))
    changes.push({energy:avg(a.map(x=>x.e)),mae:avg(a.map(x=>x.mae)),pass})
  }
  const same=evalset(rows,name,false),held=evalset(survivors,name,false)
  out.byGroup[name]={
    at26:levels[0],at52:levels[1],gateChangedOutcomes:hidden,
    expectedWithIndependentGenerations:rates.reduce((a,b)=>a*b,N),
    transitions:changes,
    keepMinusMain:band(rows.map(r=>+alive(r.lines[name])-(+alive(r.lines.train)))),
    familiar:{all:same,kept:held,removed:evalset(unfav,name,false)},
    changed:{all:evalset(rows,name,true),kept:evalset(survivors,name,true)}}
}
const compact=['family,exam,odds,map,motion,ancestor,train,drift,reset,fixed,clone,steep,gate26_train_survived']
for(const r of rows)r.tests.forEach((t,k)=>{
  const s=seeds(r.id,k,true)
  compact.push([r.id,k,k<2?0.7:0.3,s.map,s.motion,...['ancestor',...names].map(a=>t[a].e),+alive(r.lines.train)].join(','))
})
function save(name,str){fs.writeFileSync(__dirname+'/results/'+name,str+'\n')}
save('summary.json',JSON.stringify(out,null,2))
save('history.csv',lines.join('\n'))
save('new-worlds.csv',compact.join('\n'))
console.log('lives',out.lives,'updates',out.training)
for(const [key,o] of Object.entries(out.byGroup)){
  console.log(key,o.at26,o.at52,'null',o.expectedWithIndependentGenerations)
  if(key==='train')console.dir({all:o.familiar.all,kept:o.familiar.kept,changed:o.changed.all})
}
