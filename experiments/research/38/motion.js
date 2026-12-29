'use strict'
// 一个轻量的视觉预测头。没有地图、亲缘、出生、年龄或交接条件。
// 传入的视网膜是 80 位的局部点位通道，静态地形和球留给身体预测头。
// 标签完全来自下一次视觉加上自己的位移和转角，不读取对方将要做的动作。
const M=require('./base/network')
const K=6,N=M.grid.length,actions='FLRSZX'
const labels=[[0,0],[1,0],[0,1],[-1,0],[0,-1],null]
const width=1+N+actions.length+N*actions.length
const turn=(a,b,d)=>[[a,b],[-b,a],[-a,-b],[b,-a]][d]
const which=(a,b)=>Math.abs(a)+Math.abs(b)>1?-1:!a&&!b?0:a===1?1:b===1?2:a===-1?3:4
function target(prev,current,advanced,rotation){
  if(prev<0)return -1
  if(current<0)return 5
  const [a,b]=M.grid[prev],[r,s]=turn(...M.grid[current],rotation)
  const k=which(r+Number(advanced)-a,s-b)
  if(k<0)throw Error('Displacement cannot be explained by the two observations')
  return k
}
function features(pos,key,mode){
  const i=actions.indexOf(key)
  if(i<0||pos<0||pos>=N)throw Error('Invalid local motion input')
  const x=[0]
  if(mode!=='motor')x.push(1+pos)
  if(mode!=='image')x.push(1+N+i)
  if(mode==='both')x.push(1+N+actions.length+N*i+pos)
  return x
}
class Predictor {
  constructor(mode='both'){
    this.mode=mode;this.w=new Float64Array(width*K);this.updates=0
  }
  predict(pos,key){
    const x=features(pos,key,this.mode),p=new Float64Array(K)
    for(const f of x)for(let k=0;k<K;k++)p[k]+=this.w[K*f+k]
    const z=Math.max(...p)
    let sum=0
    for(let k=0;k<K;k++)sum+=p[k]=Math.exp(p[k]-z)
    for(let k=0;k<K;k++)p[k]/=sum
    return {x,p}
  }
  fit({x,p},k){
    // 同样的总步长，按本拍活跃的输入数归一化。
    for(const f of x)for(let i=0;i<K;i++)this.w[K*f+i]+=1.35/x.length*((i===k?1:0)-p[i])
    this.updates++
  }
}
function retina(eye){
  // 两个网络共用这份观测。没有露出实际对象的全局编号或坐标。
  const bits=M.pointChannel(eye.point)
  return {bits,pos:bits.indexOf(1)}
}
class Eye {
  constructor(){
    this.head=new Predictor()
    this.frames=0;this.visible=0;this.pos=-1;this.old=-1;this.pending=null;this.last=null
  }
  see(vision,advance=false,rotation=0){
    const {bits,pos}=retina(vision)
    this.frames++;this.visible+=+(pos>=0)
    this.old=this.pos;this.pos=pos;this.bits=bits
    this.last=null
    if(this.pending){
      // 这里的 pending 是前一拍已经发出的预测，严禁用本拍结果重算后再评分。
      const k=target(this.old,pos,advance,rotation)
      const {forecast,key,stop}=this.pending
      this.last={from:this.old,key,k,p:forecast.p,stop}
      this.head.fit(forecast,k)
      this.pending=null
    }
  }
  expect(key){
    if(this.pending)throw Error('Duplicated prediction')
    if(this.pos<0)return
    const forecast=this.head.predict(this.pos,key)
    // 同一观测下假如自己原地不动，另一个点会怎样？只读，不产生第二份训练样本。
    const stop=key==='F'?this.head.predict(this.pos,'S').p:null
    this.pending={forecast,key,stop}
  }
}
module.exports={Predictor,Eye,labels,features,which,target,turn,width,K}
