// Node 事件测试。仅模拟本项目使用的 DOM 方法，不检测浏览器排版。
const fs=require('fs'), vm=require('vm'), assert=require('node:assert/strict')
class Element {
  dataset={}; style={}; classList={toggle(){}}; children=[];value=''
  set innerHTML(v){this.html=v;this.children=[]}
  set textContent(v){this.text=v;this.children=[]}
  click(){this.onclick()}
  add(o){if(this.value==='')this.value=String(o.value)}
  setAttribute(){}
  insertAdjacentHTML(){}
  append(v){this.children.push(v)}
  querySelectorAll(){return this.children}
}
const html=fs.readFileSync('web/index.html','utf8')
const elements=Object.fromEntries([...html.matchAll(/ id="(.*?)"/g)].map(m=>[m[1],new Element()]))
const block=new Element()
block.dataset.i='6'
elements.type.value='cross'
elements.seq.value='3 8 2 5 7 4 9 6 2'
let tick
const ctx=vm.createContext({window:{scrollTo(){}},location:{hash:'#infer'},Option:class{constructor(t,v){this.value=v}},
  setInterval(f){tick=f},clearInterval(){tick=null},
  document:{querySelectorAll:()=>[block],querySelector:()=>block,getElementById:id=>elements[id],createElement:()=>new Element()}})
for(const f of ['model','comparison','engine','app'])vm.runInContext(fs.readFileSync('web/'+f+'.js','utf8'),ctx)
const click=k=>elements[k].click(), state=s=>vm.runInContext(s,ctx)
click('random');click('next');assert.equal(state('step'),1)
click('play');tick();click('pause');assert.equal(state('step'),2);assert.equal(tick,null)
click('reset');assert.equal(state('step'),0)
elements.seq.value='9 10 1 5 6 9 7 7 2';elements.seq.oninput();click('run');assert.match(elements.tokens.html,/存在错误/)
click('view');ctx.window.onhashchange()
for(const [t,size] of [['cross',90],['dec',81],['enc',100]]){
  elements.type.value=t
  for(const l of ['0','1'])for(const h of ['avg','0','1','2','3']){
    elements.layer.value=l;elements.head.value=h;elements.type.onchange()
    assert.equal(elements.heat.children.length,size)
    elements.heat.children.at(-1).click()
    assert.equal(state('selected'),t==='enc'?9:8)
    if(t==='dec')assert.equal(elements.heat.children.filter(a=>a.className==='mask').length,36)
  }
}
elements.values.checked=false;elements.values.onchange();assert.equal(elements.heat.children[0].text,'')
click('clear');click('run');assert(state('data===null'));assert(elements.error.text)
console.log('UI event checks passed')
