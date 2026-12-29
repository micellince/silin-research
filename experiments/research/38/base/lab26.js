// 第 38 轮只保留第 26 轮主实验的补给规则。扩大地图，普通球 28 颗，紫球 10 颗。
// 世界知道胜率，圆点只看到颜色和自己每次碰到以后的原始剂量。
const Lab26=(()=>{
  'use strict'
  const W=require('./original24.js')
  const {roll}=W
  const PURPLE=3, FIRST=60, HALF=530
  function odds(win,loss,p,later=p){
    if(![win,loss,p,later].every(Number.isFinite)||win<0||loss<0||p<0||p>1||later<0||later>1)
      throw new RangeError('Invalid energy or win probability')
    return {win,loss,p,later}
  }
  const settings={main:odds(50,26,.7)}
  // t 是已经走完的步数，t=530 的决策对应第 531 次动作。
  const probability=(s,t)=>t<HALF?s.p:s.later
  const payout=(s,u,t)=>u<probability(s,t)?s.win:-s.loss
  const amount=(seed,t,q,s)=>payout(s,roll(seed,t,100+q),t)
  function make(seed) {
    const w=W.create(seed,19)
    w.purple=w.sites.slice(28)
    for(const q of w.purple)w.kinds[q]=PURPLE
    return w
  }
  return {settings,amount,make,FIRST}
})()
module.exports=Lab26
