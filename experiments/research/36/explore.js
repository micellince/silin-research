// 本地页面的附加控件。代际观察只读取存档，对照回放使用 base 的原始权重。
const field=document.getElementById('line36'),gate=document.getElementById('gate36'),bars=document.getElementById('bars')
let active=77
function censusView(){
  const threshold=Number(gate.value)
  const ends=census[active][0]
  const cut=ends.findIndex(x=>x<threshold)
  const total=census.filter(([a])=>a.every(x=>x>=threshold)).length
  bars.replaceChildren()
  ends.forEach((x,i)=>{
    const col=document.createElement('div'),num=document.createElement('span'),b=document.createElement('b'),v=document.createElement('em')
    num.textContent='第'+i+'代'
    v.style.height=x+'%'; b.append(v)
    col.append(num,b,document.createTextNode(x.toFixed(1)))
    col.className=cut<0||i<cut?'':i===cut?'stop':'ghost'
    bars.append(col)
  })
  document.getElementById('outcome').textContent='家系 '+active+(cut<0?' · 完成 16 次交接':' · 第 '+cut+' 代剩 '+ends[cut].toFixed(3)+'，未留下后代')+'　／　共 '+total+' 家延续到第 16 代'
  document.getElementById('caution').textContent=cut<0?'期末体力直接传给唯一的孩子。改变门槛不会改写已发生的行动。':'灰色及下方复测显示必有一胎时的后续。在当前门槛下，这个家系没有第 16 代。'
}
function setLine(id){
  active=id;field.value=String(id);pause()
  const engine=load('core'),lab=load('base/lab26')
  for(let k=0;k<4;k++){
    const x=scene(engine,lab,id,k,census[id][1])
    for(let a=0;a<2;a++)if(Math.abs(x.frames[a][1000][2]-census[id][2][k][a])>.00051)throw new Error('Playback mismatch')
    series[4+k]=x
  }
  const sel=get('case')
  while(sel.options.length>4)sel.remove(2)
  for(let k=0;k<4;k++)item(k+4,'自选 · '+series[4+k].label)
  sel.value='4';pack=series[4];jump(pack.open);censusView()
}
const change=get('case').onchange
get('case').onchange=()=>{
  change()
  active=pack.id;field.value=String(active);censusView()
}
gate.onchange=censusView
document.getElementById('load36').onclick=()=>{if(!field.value||!field.reportValidity())return;setLine(field.valueAsNumber)}
field.onkeydown=e=>{if(e.key==='Enter')document.getElementById('load36').click()}
document.getElementById('next36').onclick=()=>setLine((active+1)%512)
setLine(77)
