'use strict'
// 逐拍重走每个展示案例。只从真实日志挑例子，断言第一条路线、起步、剂量和时间。
const assert=require('node:assert/strict')
const T=require('./pool'),C=require('./choices'),S=require('./world'),R=require('./base/run')
function demos(){
  const past=T.jsonl('results/first-forks.jsonl').filter(x=>x.arm==='early'&&x.d>45)
  const holdout=T.jsonl('results/repeat.jsonl').filter(r=>r.first&&r.first.from!==r.first.to&&[r.first.from,r.first.to].includes('P'))
  assert.equal(holdout.length,6)
  for(const {id,birth,route,first} of holdout){
    const t=birth+route-1
    past.push({id,t,d:route,phase:'repeat',measures:first})
  }
  const now=['old','new'].flatMap(s=>T.jsonl('results/'+s+'-flips.jsonl'))
  const one=T.jsonl('results/once.jsonl')
  const used=[
    [44331,'past','先吃紫球，还是先睡六拍'],
    [25287,'past','同一颗紫球，晚一拍就变了'],
    [14484,'past','离开视野后追紫球'],
    [12385,'past','改道后补到体力'],
    [11633,'past','同一颗紫球，早到三拍'],
    [11863,'past','先改睡眠，后改食物'],
    [10644,'past','不同计划，同一颗球'],
    [27429,'past','放弃追球，却同时到达'],
    [33029,'past','先左转还是直接去吃'],
    [40917,'past','掉头去吃身后那颗'],
    [47221,'past','同一目标，差了三拍'],
    [680,'now','当场从停留改追紫球',477],
    [11702,'now','看见后放弃眼前紫球'],
    [1780,'now','看见后晚一拍出发'],
    [2202,'now','开头一样，后来分开']
  ]
  return used.map(([id,mode,name,time])=>{
    const late=mode==='past'
    const v=(late?past:now).find(x=>x.id===id&&(time==null||x.t===time))
    assert(v)
    const birth=v.t-v.d+1,t=v.t,begin=birth-1,end=t+45
    assert(end<=1000&&t>=birth&&v.phase)
    const world={id,name,mode,phase:v.phase,t,birth,begin,end}
    const branches=[0,1].map(i=>{
      const frames=[],decisions=[]
      const opts=late?(i?C.arms.hidden:C.arms.early):(i?{adultCamera:d=>d===t-birth?'off':'all'}:{})
      let chosen,why,values,top,seq,good
      const {data}=S.run(id,'t45m24',{...opts,until:end,probe:({t:q,w,parent:p,child:c,pr,cr})=>{
        good=w.good
        if(q<begin)return
        if(q===begin&&!i){
          world.wall=Array.from(w.wall).flatMap((x,j)=>x?[j]:[])
          world.items=w.sites.map(u=>[u,w.kinds[u]===3?'P':w.kinds[u]===w.good?'G':'B'])
          world.site=w.start
        }
        // 世界格号，朝向，刚完成的动作，当前能量，触球种类和未截断的剂量。
        const item=(actor,r)=>actor?[actor.b.p,actor.b.d,r?.act||'-',+actor.b.E.toFixed(2),r?.hit?(r.hit===w.good?'G':r.hit===3?'P':'B'):'-',r?.dose||0,+(r?.blocked||0)]:null
        frames.push([item(p,pr),item(c,cr),p.eye.pos,w.sites.map(u=>+(p.b.ready[u]<=q)).join('')])
      },watch:({t:q,a,f,scores,pick})=>{
        if(q<begin)return
        const kind=o=>C.kind(o,good)
        const o=f.options[pick.chosen]
        decisions.push([q,kind(o),o.seq,pick.reason])
        if(q!==t)return
        if(v.measures){assert.equal(f.point,null);assert.equal(chosen,undefined)}else assert.equal(a.b.E,v.E)
        chosen=kind(o);why=pick.reason;seq=o.seq;top=kind(f.options[R.best(scores)])
        if(v.measures){
          const m=v.measures
          assert.deepEqual([chosen,top,why],i?[m.from,m.otherTop,m.fromWhy]:[m.to,m.top,m.toWhy])
        }else{
          const matches=late?(i?v.hidden:v.seen):{type:i?v.from:v.to,path:i?v.fromPath:v.toPath}
          assert.equal(chosen,matches.type);assert.equal(seq,matches.path)
        }
        values=scores.map((p,j)=>{
          if(!v.measures)assert.equal(p.score,i?v.paths[j].without:v.paths[j].score)
          const c=f.options[j]
          return [kind(c),c.seq,+p.score.toFixed(7),+(j===pick.chosen)]
        }).sort((a,b)=>b[2]-a[2])
      }})
      assert.equal(data.birth,birth);assert(chosen);assert.equal(frames.length,end-begin+1)
      const contacts=frames.flatMap(([p],k)=>k+begin>t&&p[4]!=='-'?[[k+begin,p[4],p[5],p[0]]]:[])
      if(late){
        if(v.measures){
          assert.deepEqual(contacts.filter(x=>x[1]==='P').map(x=>[x[0]-birth,x[3],x[2]]),i?v.measures.offHits:v.measures.seenHits)
        }else assert.deepEqual(contacts,i?v.offHits:v.visHits)
        assert(frames.slice(1,46).every(y=>i?y[2]===-1:y[2]>=0))
        assert(frames.slice(46).every(y=>y[2]===-1))
      }else{
        const ref=one.find(x=>x.id===id&&x.t===t)
        assert.deepEqual(contacts.filter(x=>x[1]==='P').map(x=>[x[0],x[3],x[2]]),i?ref.masked.hits:ref.visible.hits)
      }
      return {frames,decisions,contacts,chosen,why,seq,values,top,release:data.release}
    })
    const [a,b]=branches
    assert.notEqual(a.seq,b.seq)
    for(let q=0;q<=t-begin;q++){
      for(const j of [0,1,3])assert.deepEqual(a.frames[q][j],b.frames[q][j])
    }
    const point=q=>q.frames[t-begin][2]
    assert(point(b)===-1&&(late?point(a)===-1:point(a)>=0))
    assert.deepEqual(a.decisions.filter(x=>x[0]<t),b.decisions.filter(x=>x[0]<t))
    return {...world,branches}
  })
}
if(require.main===module){
  const d=demos()
  T.write('results/scenes.json',JSON.stringify(d)+'\n')
  for(const v of d)console.log(v.id,v.t,...v.branches.map(b=>[b.chosen,b.top,b.values[0][2],b.values[1][2],b.contacts[0]]))
}
module.exports=demos
