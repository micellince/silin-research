'use strict'
// 所有附加计算只读。只有 world.js 调用原有的控制器，测量结果不回流。
const S=require('./world'),M=require('./base/network'),V=require('./base/world')
const W=require('./base/original24'),R=require('./base/run'),assert=require('node:assert/strict')
const arms={
  solo:{off:true}, debit:{chargeOnly:true},
  hidden:{adultCamera:()=> 'off'}, live:{},
  flash:{adultCamera:age=>age===0?'all':'off'},
  early:{adultCamera:age=>age<45?'all':'off'},
  free:{},freeHidden:{adultCamera:()=> 'off'}
}
const names=Object.keys(arms),at=[0,45,180,350]
const win=d=>d<=45?0:d<=180?1:d<=350?2:3
const kind=(o,good)=>o.kind===3?'P':o.kind===good?'G':o.kind?'B':o.seq
const category=(v,o,g)=>kind(o[v],g)
const allow=(d,x)=>d<=350?x[win(d)]:null
const tag=(f,good)=>({
  purple:f.options.some(o=>o.kind===3),
  solid:f.options.some(o=>o.kind===good),
  tried:f.mem[good-1].win>0&&f.mem[2].win>0&&f.mem[2].loss>0
})
function blank(){
  return {n:0,offer:0,pick:0,intent:0,both:0,bp:0,bg:0,bi:0,known:0,kp:0,kg:0,brank:0,ge:0,top:0,
    sure:0,nap:0,travel:0,idle:0,rest:0,seen:0,alter:0,up:0,down:0,
    eaten:0,won:0,lost:0,food:0,waste:0,dist:0,turn:0,sleep:0,blocked:0,low:0,empty:0,
    sleepPressure:0,energy:0,endE:0,unique:0}
}
// 对称的二选一测量场景。左右等距离，基础移动代价相同，同一次实验做镜像。
// 从出生前的真实记忆构造只读输入，防止前面拿到哪些食物直接改变考题。
function questions(good,memory,t){
  const center=325,questions=[]
  for(const e of [25,50,85])for(const swap of [0,1]){
    const w={wall:new Uint8Array(651),kinds:new Uint8Array(651),cache:[]}
    w.kinds[center-31]=swap?3:good;w.kinds[center+31]=swap?good:3
    const eye=W.sense(w,{p:center,d:0,t,ready:new Int32Array(651)})
    const f=V.fromEye(eye,e,25,t,{get:()=>memory})
    const [a,b]=f.options
    assert(a.kind&&b.kind&&a.cost===b.cost&&a.duration===b.duration)
    assert.equal(eye.visible.length,80)
    const index=f.options.findIndex(o=>o.kind===3)
    questions.push({f,index})
  }
  return questions
}
function exam(items,net,good,show){
  let head='',top='',margin=0
  for(const {f,index} of items){
    const v=show?{...f,point:[-1,0]}:f
    const score=R.predict(v,net)
    const diff=score[index].score-score[1-index].score
    head+=diff>0?'P':diff<0?'G':'='
    top+=kind(v.options[R.best(score)],good)
    margin+=diff
  }
  return {head,top,margin:margin/6}
}
function directCount(){
  return {n:0,offer:0,both:0,changed:0,up:0,down:0,pg:0,gp:0,bothChanged:0,rankFlip:0,topFlip:0,scoreDifferent:0}
}
function rank(f,ps,good){
  let p=-Infinity,g=-Infinity
  for(let i=0;i<ps.length;i++){
    const k=f.options[i].kind
    if(k===3)p=Math.max(p,ps[i].score)
    if(k===good)g=Math.max(g,ps[i].score)
  }
  return p-g
}
function doWorld(ref,arm,opts={}){
  const {birth,id}=ref, start=birth, real=arm==='live'
  const windows=[blank(),blank(),blank()],areas=windows.map(()=>new Set())
  const direct=directCount(),flips=[],exams=[],dot=[],list=[],actions=[],select=[]
  let good,quiz,first=null,firstN=null,inherited=0,atBirth=null,firstFee=null
  const watch=({t,a,f,scores,pick})=>{
    if(t<start)return
    const d=t+1-start,z=allow(d,windows),o=f.options[pick.chosen],ch=kind(o,good)
    const {purple,solid,tried}=tag(f,good),dual=purple&&solid
    const highest=R.best(scores),best=kind(f.options[highest],good)
    const judged=pick.reason==='评分'
    const mainRank=dual?rank(f,scores,good):null
    if(first===null){first=ch;firstN=d}
    if(z){
      z.n++;z.offer+=+purple;z.pick+=+(ch==='P');z.sure+=+(ch==='G')
      z.intent+=+(ch==='P'&&judged);z.top+=+(best==='P')
      z.nap+=+(ch==='Z');z.travel+=+(ch==='F');z.idle+=+(ch==='S')
      z.rest+=+(ch==='R'||ch==='L')
      if(dual){
        z.both++;z.bp+=+(ch==='P');z.bg+=+(ch==='G')
        z.bi+=+(ch==='P'&&judged);z.ge+=+(best==='G')
        z.brank+=+(mainRank>0)
        if(tried){z.known++;z.kp+=+(ch==='P');z.kg+=+(ch==='G')}
      }
      z.seen+=+!!f.point
      select[d]=ch+':'+o.seq
    }
    let masked=null
    if(real&&f.point){
      const no=f.options.map(candidate=>M.predict(a.net,f,candidate,'point'))
      const alt=R.choose(f,no,a.motion,a.n-1),oc=f.options[alt.chosen]
      const absent=kind(oc,good)
      const diff=o.seq!==oc.seq
      direct.n++;direct.offer+=+purple;direct.both+=+dual;direct.topFlip+=+(highest!==R.best(no))
      if(dual){
        const without=rank(f,no,good)
        direct.rankFlip+=+((mainRank>0)!==(without>0))
        direct.scoreDifferent+=+(Math.abs(mainRank-without)>1e-10)
      }
      if(d===1){
        assert(!diff)
        for(let i=0;i<scores.length;i++)assert.equal(scores[i].score,no[i].score)
      }
      if(diff){
        direct.changed++;direct.bothChanged+=+dual
        const up=+(ch==='P'&&absent!=='P'),down=+(ch!=='P'&&absent==='P')
        direct.up+=up;direct.down+=down
        direct.pg+=+(absent==='P'&&ch==='G');direct.gp+=+(absent==='G'&&ch==='P')
        if(z){z.alter++;z.up+=up;z.down+=down}
        const paths=f.options.map((c,i)=>({type:kind(c,good),path:c.seq,a:c.a,b:c.b,
          score:scores[i].score,without:no[i].score}))
        flips.push({id,phase:ref.phase,t,d,pos:a.b.p,dir:a.b.d,point:f.point,E:f.E,P:f.P,dual,tried,
          weights:a.n-1,from:absent,to:ch,fromPath:oc.seq,toPath:o.seq,fromWhy:alt.reason,toWhy:pick.reason,paths})
      }
      masked={pick:absent,path:oc.seq,why:alt.reason}
    }
    if(opts.choices&&d<=350)opts.choices({t,d,arm,f,a,pick,good,scores,kind:ch,dual,masked})
  }
  const options={...arms[arm],until:real?1000:birth+350,watch,probe:ctx=>{
    const {t,parent:p,child:c,pr,w}=ctx,d=t-start,body=p.b
    if(!t)good=w.good
    if(d===-1)quiz=questions(good,p.m.get(t),t)
    if(d===0){
      assert.equal(body.p,w.start)
      assert.equal(body.E,arm==='solo'?ref.paidFrom:ref.paidFrom-52)
      firstFee=body.E;inherited=+!!p.plan
      atBirth=c?p.eye.pos:null
      if(c)assert.equal(c.eye.pos,14)
    }
    if(d>=0&&d<=350){
      const key=body.p*4+body.d
      actions.push([key,pr.act,+pr.blocked,pr.hit,pr.dose,body.E,body.P])
      if(d>0){
        const z=windows[win(d)]
        z.eaten+=+(pr.hit===3);z.won+=+(pr.hit===3&&pr.dose>0);z.lost+=+(pr.hit===3&&pr.dose<0)
        z.food+=+(pr.hit===good);z.waste+=+(!!pr.hit&&pr.hit!==good&&pr.hit!==3)
        z.blocked+=+pr.blocked;z.dist+=+pr.moved
        z.turn+=+(pr.act==='L'||pr.act==='R');z.sleep+=+(pr.act==='Z')
        z.low+=+(body.E<26);z.empty+=+pr.empty
        z.energy+=body.E;z.sleepPressure+=body.P;z.endE=body.E
        areas[win(d)].add(body.p)
      }
      if(at.includes(d)){
        exams.push(exam(quiz,p.net,good,false))
        if(real)dot.push(exam(quiz,p.net,good,true))
      }
      if(opts.frame)opts.frame(ctx)
    }
  }}
  const {data}=S.run(id,arm.startsWith('free')?'free':'t45m24',options)
  assert.equal(actions.length,351)
  for(let i=0;i<windows.length;i++){
    const z=windows[i]
    z.unique=areas[i].size
    assert(z.pick<=z.offer&&z.bp+z.bg<=z.both&&z.intent<=z.pick&&z.bi<=z.bp)
    assert.equal(z.eaten,z.won+z.lost)
  }
  if(arm==='solo')assert.equal(data.birth,null)
  else{assert.equal(data.birth,birth);assert.equal(data.paidFrom,ref.paidFrom)}
  if(arm!=='solo'&&arm!=='debit'){
    assert(data.release!==null)
    assert.equal(atBirth,arm==='hidden'||arm==='freeHidden'?-1:14)
  }
  if(arm==='debit'||arm==='solo'||arm==='hidden'||arm==='freeHidden')assert(windows.every(z=>z.seen===0))
  if(real){assert.equal(windows[0].seen,windows[0].n);assert.deepEqual(exams[0],dot[0])}
  return {row:{id,phase:ref.phase,arm,birth,good,firstFee,inherited,first,firstN,release:data.release,windows,exams,...(real?{direct,dot}:{})},
      flips,actions,select}
}
function diff(a,b){
  let route=null,act=null,body=null,hit=null,purple=null,choice=null
  for(let d=1;d<=350;d++){
    const x=a.actions[d],y=b.actions[d]
    if(a.select[d]!==b.select[d])route??=d
    if(x[1]!==y[1])act??=d
    if(x[0]!==y[0])body??=d
    if(x[3]!==y[3])hit??=d
    if((x[3]===3)!==(y[3]===3))purple??=d
    if((a.select[d]?.[0]==='P')!==(b.select[d]?.[0]==='P'))choice??=d
  }
  return {route,act,body,hit,purple,choice}
}
const pairs=[['live','hidden'],['debit','solo'],['hidden','debit'],['live','solo'],['early','hidden'],
  ['flash','hidden'],['free','freeHidden'],['live','free'],['live','early']]
function compare(ref){
  const runs={}
  for(const arm of names)runs[arm]=doWorld(ref,arm)
  const {live,debit,flash,early,hidden}=runs
  assert.deepEqual(debit.actions.slice(0,46),hidden.actions.slice(0,46))
  assert.deepEqual(debit.row.windows[0],hidden.row.windows[0])
  assert.deepEqual(early.actions.slice(0,46),live.actions.slice(0,46))
  // 单帧遮挡探针只挂在原版。剔除这三项审计计数再比对行为。
  assert.deepEqual(early.row.windows[0],{...live.row.windows[0],alter:0,up:0,down:0})
  assert.deepEqual(early.row.exams.slice(0,2),live.row.exams.slice(0,2))
  assert.deepEqual(flash.actions,hidden.actions)
  assert.deepEqual(flash.select,hidden.select)
  assert.deepEqual(flash.row.exams,hidden.row.exams)
  for(const arm of names.slice(1))assert.deepEqual(runs[arm].row.exams[0],debit.row.exams[0])
  const effects={}
  for(const [a,b] of pairs)effects[a+'-'+b]=diff(runs[a],runs[b])
  return {rows:names.map(k=>runs[k].row),flips:live.flips,paired:{id:ref.id,phase:ref.phase,birth:ref.birth,effects}}
}
module.exports={arms,names,at,win,kind,tag,rank,exam,questions,doWorld,diff,pairs,compare}
