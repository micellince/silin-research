// 输入只有主观快照 f 和待尝试选项 o。该文件不依赖地图或模拟器，也不调用环境步进。
const Mind=(()=>{
  'use strict'
  const H=32,O=5
  // 固定中心朝向上。未看见的格全零，看到空地则有单独通道。每格另存局部路径代码。
  const grid=[]
  for(let a=0;a<=5;a++)for(let b=-5;b<=5;b++)if(a*a+b*b<=25&&(a||b))grid.push([a,b])
  // 保留旧 45 格顺序，加上背后的 35 格。第七道输入只表示可见的另一个点。
  for(let a=-1;a>=-5;a--)for(let b=-5;b<=5;b++)if(a*a+b*b<=25)grid.push([a,b])
  const indexTable=new Int16Array(121).fill(-1)
  grid.forEach(([a,b],i)=>indexTable[(a+5)*11+b+5]=i)
  const index=(a,b)=>indexTable[(a+5)*11+b+5]
  const bits=7*grid.length
  const pixel=i=>2+7*i+6
  function pointChannel(point){
    const bits=new Uint8Array(grid.length)
    if(point){
      const i=index(...point)
      if(!(i>=0))throw Error('Outside retina')
      bits[i]=1
    }
    return bits
  }
  // 迁移第 27 轮的前半圈头部与身体读出。后半圈的墙、食物与路线以转身
  // 180 度后的同位置权重初始化。新物体还没有体力证据，初始连接为 0。
  function widen(original){
    const w=new Float64Array(S)
    if(original.length!==10693)throw Error('Unknown starting network')
    w.set(original.slice(0,2*H))
    grid.forEach(([a,b],i)=>{
      const old=a>=0?i:index(-a,-b)
      const start=(2+old*6)*H
      w.set(original.slice(start,start+6*H),(2+i*7)*H)
    })
    w.set(original.slice((2+45*6)*H),(2+80*7)*H)
    return w
  }
  const compress=(x,r)=>x/(r+x)
  const code=s=>{
    // 以非零数字编码动作串，长度另外输入。本轮动作最多 10 个，不会出现整数溢出。
    let x=0
    for(let i=s.length-1;i>=0;i--)x=(x+' FLRSZX'.indexOf(s[i]))/7
    return x
  }
  const eyeOffset=2
  function encode(f,o,mask='none'){
    const x=Array(eyeOffset+bits).fill(0)
    x[0]=mask==='energy'?0:f.E/25
    x[1]=mask==='pressure'?0:f.P/25
    if(mask!=='sight'){
      for(const c of f.cells)x[eyeOffset+7*index(c.a,c.b)+c.kind+1]=.12
      for(const a of f.options)if(a.kind)x[eyeOffset+7*index(a.a,a.b)+5]=.16*code(a.seq)
    }
    if(mask!=='sight'&&mask!=='point'&&f.point){
      const i=index(...f.point)
      x[pixel(i)]=f.pointBits?f.pointBits[i]:1
    }
    const old=f.previous
    x.push(mask==='sight'?0:+f.can*.12,compress(f.t,300)*.2,f.queue/5)
    x.push(old?.k===1?.2:0,old?.k===2?.2:0,old?.k===3?.2:0,
      old?code(old.seq)*.2:0,(old?.raw||0)/250,(old?.change||0)/250)
    const shown=mask!=='memory'
    // 累计统计与尚未合并的增量同时给出。由二者相减可以还原已整理的部分。
    for(const m of f.mem){
      const u=m.pending
      const v=[compress(m.n,8),m.mean/50,compress(m.win,8),compress(m.loss,8),m.last/50,
        m.age===null?-1:compress(m.age,32),compress(u.n,4),u.sum/400,compress(u.win,4),compress(u.loss,4)]
      for(const a of v)x.push(shown?.3*a:0)
    }
    const k=o.kind,m=k&&shown?f.mem[k-1]:null
    // 注意当前考虑的是哪个已见物体。这里用亲历均值，绝不读真实奖惩表。
    x.push(k===1?1:0,k===2?1:0,k===3?1.5:0,k?1:0,
      o.seq==='Z'?2:0,o.seq==='L'?.5:0,o.seq==='R'?.5:0,o.seq==='S'?.5:0,
      o.cost/5,o.duration/5,code(o.seq)*.3,(o.a??0)/10,(o.b??0)/10,
      m?m.mean/20:0,m?.n?1:0,m?.n?m.win/m.n:0,m?.n?m.loss/m.n:0)
    return x
  }
  const I=eyeOffset+bits+9+30+17
  const A=I*H,B=A+H,C=B+H*O,S=C+O
  function sparse(x){
    if(x.length!==I||!x.every(Number.isFinite))throw Error('Malformed observation')
    const a=[]
    for(let i=0;i<I;i++)if(x[i])a.push(i*H,x[i])
    return a
  }
  // 一层非线性隐藏单元，四个回归输出与一个二元概率输出。
  function forward(w,x,h,y){
    for(let j=0;j<H;j++)h[j]=w[A+j]
    for(let i=0;i<x.length;i+=2){
      const off=x[i],v=x[i+1]
      for(let j=0;j<H;j++)h[j]+=w[off+j]*v
    }
    for(let j=0;j<H;j++)if(h[j]<0)h[j]*=.05
    for(let k=0;k<O;k++){
      let z=w[C+k],o=B+k*H
      for(let j=0;j<H;j++)z+=h[j]*w[o+j]
      y[k]=k===3?1/(1+Math.exp(-z)):z
    }
  }
  function predict(w,f,o,mask='none'){
    const y=new Float64Array(O)
    forward(w,sparse(encode(f,o,mask)),new Float64Array(H),y)
    const pct=z=>Math.max(0,Math.min(100,z*100))
    const energy=pct(y[0]),pressure=pct(y[1]),queue=Math.max(0,10*y[2]),empty=y[3],objects=Math.max(0,4*y[4])
    // 评分属于程序的偏好。此处不读取当前体力、困意、物体颜色、地图真值或结算结果。
    const score=-((100-energy)**2)/100-pressure**2/100-24*empty-2*o.duration
    return {energy,pressure,queue,empty,objects,score}
  }
  return {I,H,O,A,B,C,S,grid,encode,sparse,forward,predict,index,pixel,pointChannel,widen}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=Mind
