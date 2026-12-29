'use strict'
const M=require('./network.js')
const {roll}=require('./original24.js')
const best=ps=>ps.reduce((j,p,i)=>p.score>ps[j].score?i:j,0)
function predict(f,w){return f.options.map(o=>M.predict(w,f,o))}
function choose(f,ps,seed,i){
  const top=best(ps),idle=f.options[top].seq==='S'
  // 延续前代的游走。停留得分最高时不设目标。否则仍保留 8% 自发运动。
  if(!idle&&roll(seed,i,9100)>=.08)return {chosen:top,reason:'评分'}
  const u=roll(seed,i,9101)
  const seq=u<.12?'S':f.can&&u<.72?'F':u<(f.can?.86:.56)?'L':'R'
  const chosen=f.options.findIndex(o=>o.seq===seq)
  if(chosen<0)throw Error('Missing motor choice')
  return {chosen,reason:idle?'无目标游走':'自发运动'}
}
module.exports={best,predict,choose}
