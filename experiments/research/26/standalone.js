// 只给独立网页提供本地预设、典型轨迹和单次能量核算。
const by=id=>document.getElementById(id)
const scenario=by('scenario'),number=by('worldID'),reserve=by('reserve')
function detail(){
  const t=Math.min(at,rs[1].length-1)
  const p=L.probability(cfg,rs[1][t].act?t:Math.max(t-1,0))
  const x=L.compare(cfg,+reserve.value,p)
  by('energyBefore').textContent=reserve.value
  by('compare').textContent='普通球 '+signed(x.ordinary)+'，紫球平均 '+signed(x.stored)+'。紫球赢时实收 '+signed(x.positive)+'，亏时实际扣除 '+x.negative.toFixed(1)+'。这一次耗尽的概率为 '+Math.round(x.fatal*100)+'%。'
  if(number.valueAsNumber!==seed)number.value=seed
  scenario.value=Array.from(scenario.options).find(o=>{
    const s=L.settings[o.value]
    return s&&s.win===cfg.win&&s.loss===cfg.loss&&s.p===cfg.p&&s.later===cfg.later
  })?.value||'custom'
}
function preset(s,t=undefined) {
  el.gain.value=s.win;el.loss.value=s.loss
  el.p.value=Math.round(s.p*100);el.p2.value=Math.round(s.later*100)
  el.linked.checked=s.p===s.later
  reset(t)
}
scenario.onchange=()=>preset(L.settings[scenario.value],at)
number.onchange=()=>{
  const n=number.valueAsNumber
  if(Number.isInteger(n)&&n>=250001&&n<=250512){seed=n;reset()}
  else number.value=seed
}
by('story').onclick=()=>{
  seed=250014;el.supply.value='base';preset(L.settings.main,206)
  root.scrollIntoView({block:'start'})
}
reserve.oninput=detail
onDraw=detail
detail()
