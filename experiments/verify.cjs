// 在临时目录运行原版脚本，保留归档内容。只使用 Node.js 内置模块。
'use strict'
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const { execFileSync } = require('node:child_process')
const assert = require('node:assert/strict')

const args = process.argv.slice(2)
if (args.length && !(args.length === 1 && args[0] === '--full')) {
  throw Error('用法  node verify.cjs [--full]')
}
const full = args.length === 1
const commands = {
  24: ['batch.js'],
  25: ['baseline.js', 'run.js', 'placebo.js'],
  26: ['run.js', 'audit.js'],
  27: ['train.js', 'run.js']
}
const source = path.join(__dirname, 'research')

function compare(a, b, name) {
  assert(fs.readFileSync(a).equals(fs.readFileSync(b)), name + ' 与归档内容有差异')
}
for (const id of ['25', '26', '27']) {
  compare(path.join(source, '24/world.js'), path.join(source, id, 'original24.js'), id + '/original24.js')
}
compare(path.join(source, '26/lab.js'), path.join(source, '27/lab26.js'), '27/lab26.js')

const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'silin-dots-'))
try {
  console.log('Node', process.version, full ? '从头重算并比对归档' : '复核归档并重建回放')
  for (const [id, scripts] of Object.entries(commands)) {
    const original = path.join(source, id)
    const cwd = path.join(temp, id)
    const viewer = id === '24' ? 'Dot-World.html' : 'Dot-World-' + id + '.html'
    fs.cpSync(original, cwd, {
      recursive: true,
      filter: p => p !== path.join(original, viewer) && !(full && p === path.join(original, 'results'))
    })
    const run = script => {
      console.log('  ' + id + '/' + script)
      execFileSync(process.execPath, [script], { cwd, stdio: ['ignore', 'ignore', 'inherit'] })
    }
    if (full) scripts.forEach(run)
    run('check.js')
    run('build.js')
    const results = fs.readdirSync(path.join(original, 'results')).sort()
    assert.deepEqual(fs.readdirSync(path.join(cwd, 'results')).sort(), results)
    for (const file of [...results.map(name => path.join('results', name)), viewer]) {
      compare(path.join(original, file), path.join(cwd, file), id + '/' + file)
    }
    const verified = full ? results.length + ' 份重算结果及离线回放' : '重建的离线回放'
    console.log('第 ' + id + ' 轮通过，' + verified + '与归档一致。')
  }
} finally {
  fs.rmSync(temp, { recursive: true, force: true })
}
