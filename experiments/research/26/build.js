'use strict'
const fs=require('node:fs'),L=require('./lab.js'),data=require('./results/summary.json')
const read=f=>fs.readFileSync(f,'utf8')
function make(offline){
  const files=['original24.js','lab.js','replay.js']
  if(offline)files.push('standalone.js')
  return (offline?'':read('panels.html'))+'<script>\n;(()=>{\n'+files.map(read).join('\n')+'\n})()\n</script>\n'
}
const rows=Object.entries(L.settings).map(([k,s])=>{
  const r=data.life['base/'+k]
  let title=s.p===1?'固定 +'+s.win:'+'+s.win+' / −'+s.loss+' · '+Math.round(s.p*100)+'%'
  if(s.later!==s.p)title+=' → '+Math.round(s.later*100)+'%'
  return '<tr><td>'+title+'</td><td>'+(r.aim/r.visible*100).toFixed(2)+'%</td><td>'+r.alive+'</td><td>'+r.fatal+'</td></tr>'
})
fs.writeFileSync('Dot-World-26.html',read('frame.html').replace('<main></main>',()=>'<main>'+read('panels.html')+'</main>').replace('</body>',()=>make(true)+'</body>').replace('RESULT_ROWS',()=>rows.join('\n')))
if(process.argv[2])fs.writeFileSync(process.argv[2],make(false))
