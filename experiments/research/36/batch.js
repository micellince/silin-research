'use strict'
const fs=require('node:fs'),path=require('node:path'),z=require('node:zlib')
const {Worker,isMainThread,workerData}=require('node:worker_threads')
const {N,run}=require('./family')
const dest=id=>path.join(__dirname,'results','raw',id+'.json.gz')
if(!isMainThread){
 const {i,n,count,skip}=workerData
 for(let id=i;id<count;id+=n){
   if(skip&&fs.existsSync(dest(id)))continue
   const d=run(id),tmp=dest(id)+'.partial'
   fs.writeFileSync(tmp,z.gzipSync(JSON.stringify(d)));fs.renameSync(tmp,dest(id))
   if(id%32===0)console.log('world',id,'at',new Date().toISOString())
 }
}else if(require.main===module){
  const count=Number(process.env.N||N),n=Number(process.env.JOBS||6)
  fs.mkdirSync(path.dirname(dest(0)),{recursive:true})
  if(!(Number.isInteger(n)&&n>0&&Number.isInteger(count)&&count>0&&count<=N))throw Error('Invalid batch')
  for(let i=0;i<n;i++)new Worker(__filename,{workerData:{i,n,count,skip:process.argv.includes('--resume')}})
}
function read(id){return JSON.parse(z.gunzipSync(fs.readFileSync(dest(id))))}
module.exports={read}
