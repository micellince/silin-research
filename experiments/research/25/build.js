const fs=require('node:fs')
const read=f=>fs.readFileSync(f,'utf8')
const block=read('panels.html')+'<script>\n;(()=>{\n'+['original24.js','lab.js','replay.js'].map(read).join('\n')+'\n})()\n</script>\n'
const scores=JSON.parse(read('results/summary.json')).fork
fs.writeFileSync('Dot-World-25.html',read('frame.html').replace('<main></main>',()=>'<main>'+block+'</main>').replace('FORK_DATA',()=>JSON.stringify(scores)))
if(process.argv[2])fs.writeFileSync(process.argv[2],block)
