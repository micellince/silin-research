// 沿用第 36 轮的身体预测与继承逻辑，载入适配全向视野的预训练权重。
// 隐藏的繁衍规则放在 world.js。这里连生孩子所需的能量都不知道。
'use strict'
const W=require('./base/original24'),V=require('./base/world'),M=require('./base/network')
const original=M.widen(require('./base/results/weights.json'))
const A0=72, T=1000, delta=0.002, base=()=>Array.from(original.slice(M.B,M.B+M.H))
// 每个键在各自的分区内唯一，混合后作为伪随机种子。个体拿不到这三把钥匙。
function seeds(id,g,exam=false) {
  const key=id*64+g+(exam?1<<20:0)
  return {map:W.mix(key+0x31000000),motion:W.mix(key+0x41000000),birth:W.mix(key+0x51000000)}
}
function inherit(prev,seed,scale=delta){
  return prev.map((v,j)=>v+scale*(2*W.roll(seed,j,135)-1))
}
function model(row){
  const w=original.slice()
  w.set(row,M.B)
  return w
}
function fresh(map,e){
  const ctx=V.create(map)
  ctx.b.E=e
  return ctx
}
function age(t,end){return .25+(end-.25)*(t/T)**3}
// 实际体力出来后更新体力读出，若起步时看见另一个点，也更新那个点位的输入连接。
// 只给体力误差，没有“谁出生”、剩余寿命、子女数或达标门槛等目标。
function fit(w,f,o,actual,h,y) {
  M.forward(w,M.sparse(M.encode(f,o)),h,y)
  let scale=1
  for(const a of h)scale+=a*a
  const d=.02*(actual/100-y[0])/scale
  // 在普通体力预测上同时学习这一个视觉位置对应的连接。保持选择器和
  // 偏好函数不变。既不赠送“有人跟随”的任何正分，也不惩罚它靠近。
  if(f.point){
    const off=M.pixel(M.index(...f.point))*M.H
    const err=(actual/100-y[0])*.1
    for(let j=0;j<h.length;j++)w[off+j]+=err*w[M.B+j]*(h[j]<0?.05:1)
  }
  for(let j=0;j<h.length;j++)w[M.B+j]+=h[j]*d
}
module.exports={A0,T,delta,base,seeds,inherit,model,fresh,age,fit}
