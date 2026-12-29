// 生成不联网的项目回放页和两个预选复测案例。图中的每拍都来自实际模拟。
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {read}=require('./batch'),{N}=require('./family'),core=require('./core'),L=require('./base/lab26')
process.chdir(__dirname)
function scene(core,L,id,k,row){
  const s=core.seeds(id,k,true),opt={learn:false,trace:true,odds:k<2?L.settings.main:L.odds(50,26,.30)}
  const a=core.life(s,core.base(),opt).out,b=core.life(s,row,opt).out, t=a.trace
  const first=t.frames.findIndex((x,i)=>x[4]!==b.trace.frames[i][4])
  const frames=[a.trace.frames,b.trace.frames]
  return {id,k,map:s.map,label:'家系 '+id+' · 新图 '+(1+k%2)+' · 紫球 '+(k<2?'70%':'30%'),
    first,open:Math.min(995,Math.max(1,first+58)),odds:k<2?70:30,frames,
    pass:[a.e>=26,b.e>=26],sig:[a.sig,b.sig],good:t.good,
    items:t.kinds.flatMap((v,p)=>v?[[p,v]]:[]),walls:t.wall.flatMap((v,p)=>v?[p]:[])}
}
const victories={},scenes=[]
for(let id=0;id<N&&scenes.length<2;id++){
  const r=read(id)
  if(!r.lines.train.history.every(x=>x.e>=26))continue
  for(let k=0;k<2;k++){
    const t=r.tests[k],a=t.ancestor.e>=26,b=t.train.e>=26
    if(a===b||victories[+b])continue
    const pack=scene(core,L,id,k,r.lines.train.baby.row)
    assert.deepEqual(pack.sig,[t.ancestor.sig,t.train.sig])
    victories[+b]=true
    scenes.push(pack)
  }
}
assert.equal(scenes.length,2)
const {examples,fork}=require('./fork')
scenes.unshift(...examples.map(x=>fork(x).pack))
const template=fs.readFileSync('duel.fragment','utf8'),inline=template.replace('__CASES__',JSON.stringify(scenes))
if(process.argv[2]){
  assert(Buffer.byteLength(inline)<1000000)
  fs.writeFileSync(process.argv[2],inline)
  console.log('previews',scenes.map(x=>[x.id,x.first]),Buffer.byteLength(inline))
}
if(process.argv.includes('--only-preview',3))process.exit()
const stats=require('./results/summary.json')
const census=Array.from({length:N},(_,i)=>{
  const d=read(i)
  return [d.lines.train.history.map(h=>h.e),d.lines.train.baby.row,d.tests.map(t=>[t.ancestor.e,t.train.e])]
})
// 只加载六个本地模块，浏览器内的回放沿用批跑的控制逻辑。旧 run.js 的命令行入口不会运行。
const ids=['base/original24','base/lab26','base/world','base/network','base/run','core']
const modules=ids.map(id=>{
  const js=fs.readFileSync(id+'.js','utf8').replace(/require\('\.\//g,"require('"+(id.startsWith('base/')?'base/':''))
  return "'"+id+"':function(module,require){\n"+js+"\n}"
}).join(',\n')
const bundle="const sources={"+modules+"},cache={'node:fs':{},fs:{},'base/results/weights.json':"+JSON.stringify(require('./base/results/weights.json'))+"};function load(key){key=key.replace(/\\.js$/,'');if(key in cache)return cache[key];const module={exports:{}};sources[key](module,load);return cache[key]=module.exports};\n"
const extra=fs.readFileSync('explore.js','utf8')
const embedded=[bundle,scene.toString(),"const census="+JSON.stringify(census),extra].join('\n')
const frag=inline.replace('/*EXPAND*/',()=>embedded)
const shell=fs.readFileSync('page.html','utf8').replace('<!--DUEL-->',()=>frag)
fs.writeFileSync('Dot-World-36.html',shell)
console.log(stats.lives,'episodes;',Buffer.byteLength(shell),'bytes')
