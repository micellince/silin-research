'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {execFile}=require('node:child_process'),{promisify}=require('node:util')
const jobs=Math.max(1,Math.min(6,Number(process.env.JOBS||4)))
Promise.all(Array.from({length:jobs},(_,i)=>promisify(execFile)(process.execPath,['audit.js','--all'],
  {cwd:__dirname,env:{...process.env,S37_SHARD:i+'/'+jobs}})))
  .then(results=>{
    const total={}
    for(const r of results)for(const [k,v] of Object.entries(JSON.parse(r.stdout)))total[k]=(total[k]||0)+v
    const records=fs.readFileSync('results/runs.csv','utf8').trim().split('\n').length-1
    assert.equal(records,total.worlds);assert.equal(total.solo,24);assert.equal(records*1000,total.ticks)
    console.log(total)
    fs.writeFileSync('results/audit.json',JSON.stringify(total,null,2)+'\n')
  }).catch(e=>{console.error(e);process.exitCode=1})
