'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict'),vm=require('node:vm'),path=require('node:path')
process.chdir(__dirname)
const S=require('./world'), M=require('./base/network')

// 观众看见地图，右图用角色已经拿到的传感器数据单独绘制。
// 只在这里接触到双方位置，不让回放计算成为模型输入。此函数也打包到浏览器。
function pack(sim,model,id,short=false,camera='all'){
  const frames=[]
  let walls,items,site,hidden=null,behind=null
  function view(a,r){
    if(!a)return null
    const g=new Uint8Array(80)
    for(const v of a.sight.visible)g[model.index(v.a,v.b)]=v.wall?1:2
    for(const v of a.sight.objects)g[model.index(v.a,v.b)]=v.kind+2
    const pos=a.eye.bits.indexOf(1)
    if(pos!==a.eye.pos||pos!==-1&&g[pos]<2)throw Error('Visual channel mismatch')
    // 上一帧发出的六类位移预测，条件是当时的实际动作。无预测时保留 null。
    const m=a.eye.last
    let test=null
    if(m&&r?.moved){
      const [f,b]=model.grid[m.from]
      const k=f===-1?1:b===-1?2:f===1?3:4
      if(Math.abs(f)+Math.abs(b)===1)test=[Math.round(m.p[k]*1000)/10,+(m.k===k)]
    }
    return [a.b.p,a.b.d,r?.blocked?'B':r?.act??'-',Math.round(a.b.E*10)/10,pos,g.join(''),test,a.eye.head.updates]
  }
  const {data,stats}=sim.run(id,'t45m24',{camera,probe:({t,w,parent:p,child:c,pr,cr})=>{
    if(!t){
      site=w.start
      walls=Array.from(w.wall,(v,i)=>v?i:-1).filter(i=>i>=0)
      items=w.sites.map(q=>[q,w.kinds[q]])
    }
    if(camera==='all'&&c&&p.eye.pos<0&&hidden===null){
      const a=p.b.p,b=c.b.p
      if((a%31-b%31)**2+(Math.floor(a/31)-Math.floor(b/31))**2<=25)hidden=t
    }
    if(c&&p.eye.pos===model.index(-1,0)&&behind===null)behind=t
    frames.push([view(p,pr),view(c,cr),w.sites.map(q=>+(p.b.ready[q]<=t)).join('')])
  }})
  const {birth,release,together,moves,reason}=data
  const start=short&&birth!==null?Math.max(0,birth-3):0
  const end=short&&release?Math.min(frames.length-1,Math.max(release+17,(hidden||0)+3)):frames.length-1
  return {id,camera,start,end,site,walls,items,frames:frames.slice(start,end+1),birth,release,behind,
    step:stats.firstStep,hidden,together,moves,reason,rear:stats.rear,seen:stats.seen}
}

const ids=[5,11,20,351]
const examples=ids.map(id=>pack(S,M,id,true))
const ref=fs.readFileSync('results/maps.jsonl','utf8').trim().split('\n').map(line=>JSON.parse(line))
const sights=new Map(fs.readFileSync('results/sights.jsonl','utf8').trim().split('\n').map(line=>{
  const {id,frames}=JSON.parse(line);return [id,frames]
}))
for(const v of examples){
  for(const k of ['birth','release','rear','seen','moves','together'])assert.equal(v[k],ref[v.id-1][k])
  const at=t=>v.frames[t-v.start]
  assert.equal(at(v.birth-1)[0][4],-1)
  assert.equal(at(v.birth)[0][4],14)
  assert.equal(at(v.behind)[0][4],49)
  assert.equal(at(v.step)[0][4],49)
  assert.equal(at(v.hidden)[0][4],-1)
  for(const [t,i,j,p,d,q,e,a,b] of sights.get(v.id)){
    const [u,y]=at(t)
    assert.deepEqual([u[4],y[4],u[0],u[1],y[0],y[1],u[2],y[2]],[i,j,p,d,q,e,a,b])
  }
}
const template=fs.readFileSync('round.fragment','utf8')
const fragment=template.replace('__CASES__',()=>JSON.stringify({grid:M.grid,scenes:examples}).replace(/</g,'\\u003c'))
assert(Buffer.byteLength(fragment)<1000000)
assert(!fragment.includes('\\n')&&!fragment.includes('\\"'))
if(process.argv[2]){
  const dest=path.resolve(process.argv[2])
  fs.writeFileSync(dest,fragment)
  assert.equal(fs.readFileSync(dest,'utf8'),fragment)
  console.log('Inline replay, bytes',Buffer.byteLength(fragment))
}
if(process.argv.includes('--inline-only'))process.exit()
const names=['base/original24','base/lab26','base/world','base/network','base/run','prior','motion','world']
const modules=names.map(name=>{
  const body=fs.readFileSync(name+'.js','utf8').replace(/require\('\.\//g,"require('"+(name.startsWith('base/')?'base/':''))
  return "'"+name+"':function(module,require){\n"+body+"\n}"
}).join(',\n')
const weights=JSON.stringify(require('./base/results/weights.json'))
const lib="const sources={"+modules+"},cache={'node:fs':{},'base/results/weights.json':"+weights+"};function load(key){key=key.replace(/\\.js$/,'');if(Object.hasOwn(cache,key))return cache[key];const module={exports:{}};sources[key](module,load);return cache[key]=module.exports};\n"+pack.toString()
const sandbox={}
vm.runInNewContext(lib+";this.test=(id,cam)=>pack(load('world'),load('base/network'),id,false,cam)",sandbox)
for(const id of [1,3,5,11,20,351,1786,2304]){
  const page=sandbox.test(id)
  const sim=pack(S,M,id)
  assert.equal(JSON.stringify(page),JSON.stringify(sim))
  assert.equal(page.birth,ref[id-1].birth)
  assert.equal(page.release,ref[id-1].release)
}
for(const id of [5,66,1634]){
  const world=sandbox.test(id,'all'),no=sandbox.test(id,'off')
  assert.equal(no.birth,world.birth)
  assert.equal(no.seen,0)
  assert.equal(no.frames.findIndex((f,i)=>f[0][2]!==world.frames[i][0][2]),ref[id-1].actionDiff??-1)
  assert.equal(JSON.stringify(no),JSON.stringify(pack(S,M,id,false,'off')))
}
const births=ref.filter(x=>x.birth).map(x=>x.id)
assert.equal(births.length,sights.size)
const lab=[lib,"const births="+JSON.stringify(births),fs.readFileSync('lab.js','utf8')].join('\n')
const player=fragment.replace('/*LAB38*/',()=>lab)
const shell=fs.readFileSync('page.html','utf8').replace('<!--REPLAY-->',()=>player)
assert(!shell.includes('/*LAB38*/')&&!shell.includes('__CASES__'))
for(const script of shell.matchAll(/<script>([\s\S]+?)<\/script>/g))new vm.Script(script[1])
fs.writeFileSync('Dot-World-38.html',shell)
console.log('Offline replay, four cut checks and eight full equivalence checks OK',Buffer.byteLength(shell),'bytes')
