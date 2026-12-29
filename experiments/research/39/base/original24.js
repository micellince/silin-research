// Silin 38 · 在 24 的几何上扩展全视野。浏览器和 Node 运行同一份物理、学习和决策代码。
// 每个世界的地图和复生位置固定。动作与外观随机数永远分流，避免分支改变后续抽样。
const DotWorld = (() => {
  'use strict'
  const W=31,H=21,N=W*H, D=[1,W,-1,-W], MAX=1000, START=72, GAIN=26, WAIT=90, RANGE=5
  const costs={F:1,L:.64,R:.64,S:.4}
  function mix(x){
    x=Math.imul(x^(x>>>16),0x7feb352d)
    x=Math.imul(x^(x>>>15),0x846ca68b)
    return (x^(x>>>16))>>>0
  }
  function roll(seed,t,k){return mix(seed+Math.imul(t+1,0x9e3779b1)+Math.imul(k,0x85ebca77))/4294967296}
  function create(seed,density=9){
    const wall=new Uint8Array(N), kinds=new Uint8Array(N)
    let n=0
    const int=max=>Math.floor(roll(seed,n++,19)*max)
    for(let i=0;i<N;i++)wall[i]=+(i%W===0||i%W===W-1||i<W||i>=N-W)
    // 分散的小型隔墙。只接受仍连通、出生点仍开放的布局。
    const start=(N-1)/2, reserved=new Set([start,...D.map(d=>start+d)])
    for(let i=0;i<19;i++){
      const len=2+int(4),step=int(2)?W:1
      const y=2+int(H-4-(step===W?len-1:0)), x=2+int(W-4-(step===1?len-1:0))
      const line=Array.from({length:len},(_,j)=>y*W+x+j*step)
      if(line.some(p=>reserved.has(p)||wall[p]||D.some(d=>wall[p+d])))continue
      for(const p of line)wall[p]=1
      const seen=new Set([start])
      for(const p of seen)for(const d of D)if(!wall[p+d])seen.add(p+d)
      if(seen.size+wall.reduce((a,b)=>a+b,0)!==N)for(const p of line)wall[p]=0
    }
    const cells=[]
    for(let i=0;i<N;i++)if(!wall[i]&&!reserved.has(i))cells.push(i)
    // 前缀相同，密度变化仅增删最后几对信号，既有位置和颜色保持不变。
    const sites=[]
    for(let i=0;i<density*2;i++){
      const p=cells.splice(int(cells.length),1)[0]; sites.push(p); kinds[p]=1+i%2
    }
    return {seed,wall,kinds,sites,start,orient:Math.floor(4*roll(seed,0,7)),good:1+Math.floor(2*roll(seed,0,8)),cache:[]}
  }
  // 相对位置。用格子中心连线判遮挡；正穿墙角时检查两侧格，任何一侧有墙都挡住。
  const rays=[]
  for(let a=0;a<=RANGE;a++)for(let b=-RANGE;b<=RANGE;b++){
    if(a*a+b*b>RANGE*RANGE||(!a&&!b))continue
    let x=0,y=0,blocks=[],u=Math.abs(b),s=Math.sign(b)
    while(x<a||y<u){
      const l=(2*x+1)*u, r=(2*y+1)*a
      if(l===r){blocks.push([x+1,y*s],[x,(y+1)*s]);x++;y++}
      else if(l<r)x++
      else y++
      if(x!==a||y!==u)blocks.push([x,y*s])
    }
    rays.push({a,b,blocks})
    // 同一条线左右反射，背后使用和前方完全相同的墙角规则。侧边不重复。
    if(a)rays.push({a:-a,b,blocks:blocks.map(([i,j])=>[-i,j])})
  }
  // 把全图封在传感器后。控制器只接收局部坐标、是否有墙和当前可见的外观。
  // 预先算好同一姿势下不随时间改变的射线和两种直角走法。
  function geometry(w,p,d){
    const key=p*4+d
    if(w.cache[key])return w.cache[key]
    const f=D[d],r=D[(d+1)%4],visible=[],open=new Set(),contacts=[]
    for(const {a,b,blocks} of rays){
      const q=p+a*f+b*r
      if(blocks.some(([i,j])=>w.wall[p+i*f+j*r]))continue
      visible.push({a,b,wall:!!w.wall[q]})
      if(!w.wall[q])open.add(q)
    }
    for(const {a,b,wall} of visible){
      if(wall)continue
      const q=p+a*f+b*r
      if(!w.kinds[q])continue
      const across=Math.abs(b), turn=b>0?'R':'L',back=b>0?'L':'R'
      const paths=[]
      // 接下来几步是身体运动的显式先验，不把导航说成学出来的。
      function route(seq){
        let dir=d,at=p,cost=0;const via=[]
        for(const action of seq){
          cost+=costs[action]
          if(action==='F'){
            at+=D[dir]
            if(!open.has(at))return
            if(at!==q&&w.kinds[at])via.push(at)
          }else dir=(dir+(action==='L'?3:1))%4
        }
        paths.push({seq,cost,via})
      }
      if(a<0){
        // 后半圈同样可以选作目标。转身动作也要花时间和体力。
        const along='F'.repeat(-a)
        if(!b)route('LL'+along)
        else{
          route('LL'+along+back+'F'.repeat(across))
          route(turn+'F'.repeat(across)+turn+along)
        }
      }else if(!b)route('F'.repeat(a))
      else{
        route('F'.repeat(a)+turn+'F'.repeat(across))
        if(a)route(turn+'F'.repeat(across)+back+'F'.repeat(a))
      }
      contacts.push({q,a,b,kind:w.kinds[q],paths})
    }
    return w.cache[key]={visible,open,contacts,can:!w.wall[p+f]}
  }
  function locate(g,body,other,camera){
    if(other===null||camera==='off'||!g.open.has(other))return null
    const dx=other%W-body.p%W,dy=Math.floor(other/W)-Math.floor(body.p/W)
    const [a,b]=[[dx,dy],[dy,-dx],[-dx,-dy],[-dy,dx]][body.d]
    if(a<0&&camera==='front')return null
    return [a||0,b||0]
  }
  function sense(w,body,other=null,camera='all'){
    const g=geometry(w,body.p,body.d),objects=[]
    for(const c of g.contacts)if(body.ready[c.q]<=body.t){
      const path=c.paths.find(x=>x.via.every(q=>body.ready[q]>body.t))
      objects.push({a:c.a,b:c.b,kind:c.kind,seq:path?path.seq:'',cost:path?path.cost:Infinity})
    }
    return {can:g.can,visible:g.visible,objects,point:locate(g,body,other,camera)}
  }
  return {W,H,D,MAX,START,GAIN,WAIT,RANGE,costs,mix,roll,create,geometry,sense}
})()
module.exports=DotWorld
