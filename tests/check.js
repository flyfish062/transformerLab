require('../web/model.js')
const {infer,parseInput}=require('../web/engine.js'), assert=require('node:assert')
for(const s of ['','1 2','1 2 3 4 5 6 7 8 0','1 2 3 4 5 6 7 8 11','1 2 3 4 5 6 7 8 a'])assert.throws(()=>parseInput(s))
const refs=require('../results/reference.json')
assert.deepStrictEqual(model.history,require('../results/loss.json'))
assert.deepStrictEqual(model.trace,require('../results/trace.json'))
assert.deepStrictEqual(model.failure,require('../results/failures.json')[0]?.x ?? null)
for (const row of model.trace.epochs) {
  assert.equal(row.pred.length,9)
  row.loss.forEach((n,i)=>{
    assert(Number.isFinite(n) && n>=0)
    const prob=Math.exp(-n)
    assert(prob<=row.confidence[i]+1e-6)
    if(row.pred[i]===model.trace.x[i])assert(Math.abs(prob-row.confidence[i])<1e-6)
  })
}
const result={cases:refs.length,model:model.info.id,tolerance:1e-5,p:0,enc:0,dec:0,cross:0}
for(const r of refs){
  const a=infer(parseInput(r.x.join('，')))
  assert.deepStrictEqual(a.y,r.y)
  for(const k of ['p','enc','dec','cross']){
    const v=(a[k]||a.att[k]).flat(Infinity), u=(r[k]||r.att[k]).flat(Infinity)
    assert.equal(v.length,u.length)
    v.forEach((n,i)=>result[k]=Math.max(result[k],Math.abs(n-u[i])))
    assert(result[k]<=result.tolerance)
  }
}
console.log(result)
require('fs').writeFileSync('results/parity.json',JSON.stringify(result))
