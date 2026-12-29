'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict'),vm=require('node:vm'),path=require('node:path')
process.chdir(__dirname)
const S=require('./world')
function pack(sim,id,mode,label) {
  const {data:r,trace:f}=sim.run(id,mode,{trace:true}), limits=sim.modes[mode]
  return {id,mode,label,limits,site:f.site,good:f.good,walls:f.wall.flatMap((k,p)=>k?[p]:[]),
    items:f.kinds.flatMap((k,p)=>k?[[p,k]]:[]),frames:f.frames,
    birth:r.birth,firstEntry:r.firstEntry,release:r.release,meal:r.firstGain===null?null:r.release+r.firstGain,
    stats:r}
}
const samples=[[29,'29 号 · 第二次回到中心'],[1,'1 号 · 45 拍就走够了'],[1677,'1677 号 · 走完用了 92 拍'],[371,'371 号 · 独立后很快进食']]
const scenes=samples.map(([id,name])=>pack(S,id,'t45m24',name))
const ref=fs.readFileSync('results/worlds.jsonl','utf8').trim().split('\n').map(a=>JSON.parse(a))
for(const v of scenes)assert.deepEqual(v.stats,ref[v.id-1].find(a=>a.mode===v.mode))
const template=fs.readFileSync('duckling.fragment','utf8')
const fragment=template.replace('__CASES__',()=>JSON.stringify(scenes).replace(/</g,'\\u003c'))
assert(Buffer.byteLength(fragment)<1000000)
if(process.argv[2]){
  const dest=path.resolve(process.argv[2])
  fs.writeFileSync(dest,fragment)
  assert.equal(fs.readFileSync(dest,'utf8'),fragment)
  console.log('Inline replay, bytes',Buffer.byteLength(fragment))
}
if(process.argv.includes('--inline-only'))process.exit()
const names=['base/original24','base/lab26','base/world','base/network','base/run','prior','world']
const modules=names.map(name=>{
  const body=fs.readFileSync(name+'.js','utf8').replace(/require\('\.\//g,"require('"+(name.startsWith('base/')?'base/':''))
  return "'"+name+"':function(module,require){\n"+body+"\n}"
}).join(',\n')
const weights=JSON.stringify(require('./base/results/weights.json'))
const lib="const sources={"+modules+"},cache={'node:fs':{},'base/results/weights.json':"+weights+"};function load(key){key=key.replace(/\\.js$/,'');if(Object.hasOwn(cache,key))return cache[key];const module={exports:{}};sources[key](module,load);return cache[key]=module.exports};\n"+pack.toString()
const sandbox={}
vm.runInNewContext(lib+";this.test=(id,m)=>pack(load('world'),id,m,'verify')",sandbox)
for(const [id,m] of [[29,'t45m24'],[1,'free'],[1677,'m24'],[134,'t180'],[2,'duck'],[3072,'t45']]){
  assert.equal(JSON.stringify(sandbox.test(id,m)),JSON.stringify(pack(S,id,m,'verify')))
}
const s=require('./results/summary')
const hold=s.holdout
const modeNames={free:'立即独立',t45:'45 拍',m24:'24 步',t45m24:'45 拍且 24 步',t90:'90 拍',duck:'90 拍且 24 步',t180:'180 拍'}
const birthIds=[...ref.map(a=>a[0]),...fs.readFileSync('results/check.jsonl','utf8').trim().split('\n').map(a=>JSON.parse(a)).filter(x=>x.id>2048).map(x=>x.group[0])].filter(x=>x.birth).map(x=>x.id)
assert.equal(birthIds.length,s.main.births+hold.births)
const lab=[lib,"const names="+JSON.stringify(modeNames), "const births="+JSON.stringify(birthIds),fs.readFileSync('lab.js','utf8')].join('\n')
const player=fragment.replace('/*LAB37*/',()=>lab)
const report=(name,sample)=>Object.entries(sample.groups).map(([k,d])=>{
  const cells=[name,modeNames[k],d.together[2],d.moves[2],d.childE[2].toFixed(1),d.positiveBeforeZero+' / '+sample.births,d.zero90+' / '+sample.births]
  return '<tr'+(k==='t45m24'?' class="picked"':'')+'>'+cells.map(v=>'<td>'+v+'</td>').join('')+'</tr>'
}).join('\n')
const shell=fs.readFileSync('page.html','utf8')
  .replace('<!--REPLAY-->',()=>player)
  .replace('<!--RESULTS-->',()=>report('复测',hold)+report('主批',s.main))
  .replace('<!--MODES-->',()=>Object.entries(modeNames).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join(''))
assert(!shell.includes('/*LAB37*/')&&!shell.includes('__CASES__'))
for(const script of shell.matchAll(/<script>([\s\S]+?)<\/script>/g))new vm.Script(script[1])
fs.writeFileSync('Dot-World-37.html',shell)
console.log('Standalone replay and six equivalence checks OK',Buffer.byteLength(shell),'bytes')
