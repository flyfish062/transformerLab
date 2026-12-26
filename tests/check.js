require('../web/model.js')
const {infer,parseInput}=require('../web/engine.js'), assert=require('node:assert')
for(const s of ['','1 2','1 2 3 4 5 6 7 8 0','1 2 3 4 5 6 7 8 11','1 2 3 4 5 6 7 8 a'])assert.throws(()=>parseInput(s))
const refs=require('../results/reference.json')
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
