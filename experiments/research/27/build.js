'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {historical}=require('./world.js'),{replay}=require('./run.js')
const old=historical()
old.chosen=old.options.findIndex(o=>o.seq==='F')
assert(old.chosen>=0)
const frames=replay(272001,180).map(({f,actual})=>({...f,result:actual}))
const nap=frames.findIndex(f=>f.queue&&f.options[f.chosen].seq==='Z')
assert(nap>=0)
const read=name=>fs.readFileSync(name,'utf8')
const bundle=read('network.js')+'\nconst demo=(()=>{\n'+
  'const w='+read('results/weights.json')+';\n'+
  'const data='+JSON.stringify({frames,old,nap})+';\n'+
  'data.predict=(f,E,P)=>f.options.map(o=>Mind.predict(w,{...f,E,P},o));return data\n})()\n'
const html=read('viewer.html').replace('/*BUNDLE27*/',()=>bundle)
assert(!html.includes('/*BUNDLE27*/'))
new Function(html.split('<script>')[1].split('</script>')[0])
fs.writeFileSync('Dot-World-27.html',html)
console.log('Built offline replay, first loaded nap',nap+1)
