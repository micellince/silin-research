// node build.js [自选的片段路径]。不依赖外部库或联网。
const fs=require('node:fs')
const read=f=>fs.readFileSync(f,'utf8')
const runtime=read('world.js')+'\n'+read('viewer.js')
const fragment=read('view.html')+'<script>\n;(()=>{\n'+runtime+'\n})()\n</script>\n'
fs.writeFileSync('Dot-World.html',read('frame.html').replace('<main></main>',()=>'<main>'+fragment+'</main>'))
if(process.argv[2])fs.writeFileSync(process.argv[2],fragment)
