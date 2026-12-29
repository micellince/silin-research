'use strict'
// 真正重跑两次，只遮这一次重新选路的圆点输入。其余时间双方视野都正常。
// 所有视觉掩码由外部实验器产生，不把预知的结果写入个体。
const S=require('./world'),C=require('./choices'),R=require('./base/run'),M=require('./base/network')
const T=require('./pool'),assert=require('node:assert/strict')
function walk(x,mask,full=false){
  const t0=x.t,end=Math.min(1000,t0+45),begin=t0-3
  const shots=[],picks=[]
  let meta,net,point
  S.run(x.id,'t45m24',{until:end,adultCamera:dt=>mask&&dt===x.d-1?'off':'all',
    watch:({t,a,f,pick,scores})=>{
      if(t<t0)return
      const o=f.options[pick.chosen]
      if(t===t0){
        net=a.net.slice()
        assert.equal(a.b.p,x.pos);assert.equal(a.b.E,x.E)
        assert.deepEqual(f.point,mask?null:x.point)
        assert.equal(pick.reason,mask?x.fromWhy:x.toWhy)
        assert.equal(o.seq,mask?x.fromPath:x.toPath)
        assert.equal(f.options.length,x.paths.length)
        for(let i=0;i<scores.length;i++)assert.equal(scores[i].score,mask?x.paths[i].without:x.paths[i].score)
        point=M.encode(f,o)
      }
      picks.push([t,C.kind(o,meta.good),o.seq,pick.reason])
    },probe:({t,w,parent:p,child:c,pr,cr,data:r})=>{
      if(t<begin)return
      if(t===begin)meta={id:x.id,birth:r.birth,site:w.start,good:w.good,begin,end,
        wall:[...w.wall].flatMap((a,i)=>a?[i]:[]),items:w.sites.map(i=>[i,w.kinds[i]])}
      const shot=(a,u)=>a?[a.b.p,a.b.d,u?.act??'-',+a.b.E.toFixed(3),u?.hit||0,u?.dose||0,+!!u?.blocked]:null
      shots.push([shot(p,pr),shot(c,cr),p.eye.pos,full?w.sites.map(i=>+(p.b.ready[i]<=t)).join(''):null])
    }})
  assert(net)
  return {meta,shots,picks,net,point}
}
function fork(x,full=false){
  const a=walk(x,false,full),b=walk(x,true,full)
  assert.deepEqual(a.net,b.net)
  assert.deepEqual(a.shots.slice(0,3),b.shots.slice(0,3))
  assert.deepEqual(a.shots[3].slice(0,2),b.shots[3].slice(0,2))
  assert.equal(a.shots[3][2],M.index(...x.point));assert.equal(b.shots[3][2],-1)
  const window=a.meta.end-x.t
  const base=3
  const next=u=>{
    const frames=u.shots.slice(base+1)
    const hits=frames.flatMap((s,i)=>s[0][4]===3?[[x.t+1+i,s[0][0],s[0][5]]]:[])
    return {hits,food:frames.filter(s=>s[0][4]===a.meta.good).length,sleep:frames.filter(s=>s[0][2]==='Z').length,
      pos:u.shots.at(-1)[0][0],energy:u.shots.at(-1)[0][3]}
  }
  const apart=a.shots.findIndex((r,i)=>r[0][0]!==b.shots[i][0][0]||r[0][1]!==b.shots[i][0][1])
  const res={id:x.id,phase:x.phase,t:x.t,window,firstDiff:apart<0?null:apart+a.meta.begin,
    visible:next(a),masked:next(b)}
  if(full)Object.assign(res,{input:x,meta:a.meta,bodies:[a.shots,b.shots],plans:[a.picks,b.picks]})
  return res
}
if(require.main===module){
  const flips=['old','new'].flatMap(k=>T.jsonl('results/'+k+'-flips.jsonl'))
  const rows=flips.map(x=>fork(x))
  T.rows('results/once.jsonl',rows)
  for(const k of ['old','new']){
    const g=rows.filter(r=>r.phase===k&&r.window===45)
    console.log(k,g.length,'complete',g.filter(r=>r.visible.hits.length!==r.masked.hits.length).length,'different purple contact totals')
  }
}
module.exports={fork}
