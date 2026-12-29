'use strict'
const T=require('./pool'),fs=require('node:fs'),assert=require('node:assert/strict'),vm=require('node:vm')
const read=p=>fs.readFileSync(p,'utf8')
const scene=read('results/scenes.json').trim()
const models=JSON.parse(scene)
assert.equal(new Set(models.map(x=>x.id)).size,15)
const frag=read('decision.fragment').replace('__SILIN_SCENES__',()=>scene)
assert(Buffer.byteLength(frag)<1000000)
assert(!frag.includes('\\n')&&!frag.includes('\\"'))
const script=frag.match(/<script>([\s\S]*?)<\/script>/)[1]
new vm.Script(script)
for(const m of script.matchAll(/by\('([\w-]+)'\)/g))assert(frag.includes('id="d39-'+m[1]+'"'))
const inline=process.argv.indexOf('--inline')
if(inline>=0)T.write(process.argv[inline+1],frag)
const stats=require('./results/new-summary.json').windows['01-45'].arms
const extra=require('./results/extra.json')
const third=fs.existsSync('results/repeat-summary.json')?require('./results/repeat-summary.json'):null
if(!third&&!process.argv.includes('--preview'))throw Error('Run confirm.py first')
const num=n=>n.toLocaleString('en-US')
const fmt=n=>n.toFixed(2)+'%'
const table=rows=>rows.map(a=>'<tr>'+a.map((v,i)=>i?'<td>'+v+'</td>':'<th scope="row">'+v+'</th>').join('')+'</tr>').join('')
const samples=[['探索',extra.old.n,extra.old.forks.early.by45,extra.old.forks.early.late],['复测',extra.new.n,extra.new.forks.early.by45,extra.new.forks.early.late]]
if(third)samples.push(['独立复核',third.birth,third.by45,third.late])
const describe=u=>{
  const changed=a=>a[0]+a[2],v=u.laterPurpleCounts
  const [less,same,more]=u.directions.eaten
  return '另换 '+num(u.maps)+' 张地图。'+u.late+' 对在信号关闭后才第一次改选，'+u.lateSleep+' 次涉及睡眠，'+u.firstPurple+' 次涉及紫球。跟到第 350 拍，'+changed(v.allLate)+' 对吃到的紫球数不同，其中 '+changed(v.firstNotPurple)+' 对最早改选的两条路线都没把紫球当目标。再看全部 '+num(u.birth)+' 个家庭，见过幼崽的版本有 '+less+' 个少吃、'+more+' 个多吃、'+num(same)+' 个总数不变。'
}
const result=third?describe(third):''
const page=read('page.html').replace('__REPLAY__',()=>frag).replace('__RESULT__',result)
  .replace('__ROWS__',table([['solo','不转出体力'],['debit','只扣 52 点'],['hidden','幼崽不可见'],['live','幼崽可见']].map(([id,label])=>{
    const {averages:q,counts:c}=stats[id];return [label,fmt(q.dualPurple),fmt(q.dualGood),num(c.eaten)]
  })))
  .replace('__COHORTS__',table(samples.map(([name,n,by45,late])=>[name,num(n),num(by45),num(late),num(n-by45-late)])))
assert(!page.includes('__REPLAY__')&&!page.includes('__SILIN_'))
assert(!page.match(/https?:\/\//))
for(const m of page.matchAll(/<script>([\s\S]*?)<\/script>/g))new vm.Script(m[1])
T.write(third?'Dot-World-39.html':'.preview/index.html',page)
console.log('Replay ready',models.length,Buffer.byteLength(page),Buffer.byteLength(frag),third?'all cohorts':'preview')
