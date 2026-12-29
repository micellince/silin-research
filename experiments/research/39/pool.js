'use strict'
const {Worker,workerData,isMainThread,parentPort}=require('node:worker_threads')
const fs=require('node:fs'),path=require('node:path')
process.chdir && isMainThread && process.chdir(__dirname)
function jsonl(file){
  const data=fs.readFileSync(file,'utf8').trim()
  return data?data.split('\n').map(row=>JSON.parse(row)):[]
}
function write(file,data){
  fs.mkdirSync(path.dirname(file),{recursive:true})
  fs.writeFileSync(file+'.partial',data)
  fs.renameSync(file+'.partial',file)
}
const rows=(file,list)=>write(file,list.map(x=>JSON.stringify(x)+'\n').join(''))
function run(file,targets,work,finish){
  if(!isMainThread){
    const {jobs,lane,total}=workerData
    if(targets.length!==total)throw Error("Worker cohort mismatch")
    for(let i=lane;i<targets.length;i+=jobs)parentPort.postMessage({i,row:work(targets[i])})
    return
  }
  const jobs=Math.min(6,Math.max(1,Math.floor(Number(process.env.JOBS)||4)))
  const out=Array(targets.length)
  let n=0
  Promise.all(Array.from({length:jobs},(_,lane)=>new Promise((resolve,reject)=>{
    const w=new Worker(file,{argv:process.argv.slice(2),workerData:{lane,jobs,total:targets.length}})
    w.on('message',({i,row})=>{
      out[i]=row
      if(++n%500===0)console.log(path.basename(file),n,'/',targets.length)
    })
    w.on('error',reject)
    w.on('exit',code=>code?reject(Error('Worker status '+code)):resolve())
  }))).then(()=>{
    if(n!==targets.length||out.includes(undefined))throw Error('Missing world')
    finish(out)
  }).catch(e=>{console.error(e);process.exitCode=1})
}
module.exports={jsonl,write,rows,run}
