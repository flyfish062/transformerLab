const $=id=>document.getElementById(id), c=model.info, stats=c.stats
const pct=v=>(100*v).toFixed(2)+'%', list=n=>Array.from({length:n},(_,i)=>i)
const defaultSeq=$('seq').value
$('stats').innerHTML=[['参数量',c.params.toLocaleString()],['编码 / 解码',c.N+' / '+c.N],['注意力头',c.h],['隐藏维 / FFN',c.d_model+' / '+c.d_ff],['Token 准确率',pct(stats.tokens/(9*stats.samples))],['整句准确率',pct(stats.exact/stats.samples)]].map(([a,b])=>'<label>'+a+'<b>'+b+'</b></label>').join('')
$('env').textContent=[c.system,c.device.toUpperCase(),'Python '+c.python,'PyTorch '+c.torch,'词表 '+c.V,'独立测试 '+stats.samples+' 条','权重 '+c.id.slice(0,8)].join('　·　')
const descriptions=[
 ['源端嵌入','将起始符和输入数字映射为向量，再加上正弦位置编码。','[B,10] → [B,10,32]','src_embed(src)'],
 ['目标端嵌入','每步只接收起始符与已生成的数字。','[B,t] → [B,t,32]','tgt_embed(tgt)'],
 ['编码器自注意力','每一位都能读取全部有效输入，四个头分别聚合信息。','[B,10,32] → 同形','self_attn(x,x,x,mask)'],
 ['逐位置前馈','每个位置独立经过线性变换、ReLU 和降维。','32 → 64 → 32','feed_forward(x)'],
 ['层归一化','子层使用 Pre-LN。堆叠结束后再做一次归一化。','[B,L,32] → 同形','a_2 * (x-mean) / (std+1e-6) + b_2'],
 ['因果自注意力','第 t 行只能读取前 t 位前缀，未来位置的概率为零。','[B,t,32] → 同形','self_attn(x,x,x,tgt_mask)'],
 ['交叉注意力','解码器提供 Query，编码器最终输出提供 Key 和 Value。每个头产生 t × 10 的关注分布。','[B,t,32] + [B,10,32] → [B,t,32]','src_attn(x,m,m,src_mask)'],
 ['输出预测','取末位的对数概率，选择最大项并追加到前缀，循环九次。','[B,32] → [B,11]','generator(out[:, -1])']]
const blocks=document.querySelectorAll('[data-i]')
for(const el of blocks)el.onclick=el.onmouseenter=()=>{
  blocks.forEach(v=>v.classList.toggle('chosen',el===v))
  const [name,explain,dims,code]=descriptions[el.dataset.i]
  $('detail').innerHTML='<small>MODULE　/　'+(+el.dataset.i+1)+'</small><h2>'+name+'</h2><p>'+explain+'</p><p>'+dims+'</p><code>'+code+'</code><p>B 为批量大小，t 为前缀长度。</p><a href="#attention">查看注意力矩阵 →</a>'
}
document.querySelector('[data-i="6"]').click()
const color=v=>'rgb('+[239-217*v,245-177*v,255-64*v].join(',')+')'
function compareView(){
  if(!comparison||comparison.id!==c.id)return '待验证 · 当前权重尚无匹配的 MindSpore 实测结果。'
  const a=comparison
  return 'PyTorch '+a.torch+' / MindSpore '+a.mindspore+' · CPU · atol = rtol = 1e−5 · '+a.cases.filter(v=>v.ok).length+'/6 通过<p>'+a.source+' · 头 1 · '+a.input.join(' ')+'</p><div class="maps">'+a.maps.map((m,i)=>{
    const max=i===2?Math.max(...m.flat()):1
    return '<section>'+['PyTorch','MindSpore','绝对误差'][i]+' · 0 – '+max+'<div>'+m.flat().map(v=>'<i title="'+v+'" style="background:'+color(v/(max||1))+'"></i>').join('')+'</div></section>'
  }).join('')+'</div>'+a.cases.map(v=>'<details><summary>'+v.name+' · '+(v.ok?'PASS':'FAIL')+' · 权重最大误差 '+v.metrics.weights.max+'</summary><pre style="overflow:auto">'+JSON.stringify(v,null,2)+'</pre></details>').join('')
}
$('compare').innerHTML=compareView()
let data=null,step=0,timer,selected=0
const stop=()=>clearInterval(timer)
function bars(p,names){
  return p.map((v,i)=>'<div class="bars"><span>'+names[i]+'</span><div><i style="width:'+v*100+'%"></i></div>'+ (v*100).toFixed(4)+'%</div>').join('')
}
function draw(){
  const {x,y,p}=data
  function line(title,a,out){
    return '<div class="line">'+title+a.map((v,i)=>'<b class="'+(step===i+1?'now ':'')+(out&&i<step&&x[i]!==v?'wrong':'')+'">'+(out&&i>=step?'·':v)+'</b>').join('')+'</div>'
  }
  const hits=y.slice(0,step).filter((v,i)=>v===x[i]).length
  $('tokens').innerHTML=line('输入',x,false)+line('输出',y,true)+'<p>第 '+step+' / 9 步　'+(step?'已生成 Token 准确率 '+pct(hits/step):'等待解码')+(step===9?(hits===9?'　全部匹配':'　存在错误'):'')+'</p>'
  if(!step){$('prob').textContent='单步查看候选概率，或点击运行显示完整结果。';return}
  const row=p[step-1],ids=list(c.V).sort((a,b)=>row[b]-row[a]).slice(0,5)
  $('prob').innerHTML='<h2>第 '+step+' 步 · Top 5 候选</h2>'+bars(ids.map(i=>row[i]),ids)
}
function invalidate(){
  stop();data=null;step=0;selected=0
  for(const id of ['tokens','error','prob','heat','bars','sample','focus'])$(id).textContent=''
}
function ready(){
  if(data)return true
  try{data=infer(parseInput($('seq').value));return true}
  catch(e){$('error').textContent=e.message;return false}
}
function setInput(v){
  invalidate();$('seq').value=v
  if(v&&ready())draw()
}
$('seq').oninput=invalidate
$('seq').onkeydown=e=>{if(e.key==='Enter')$('run').click()}
$('clear').onclick=()=>setInput('')
$('random').onclick=()=>setInput(list(9).map(()=>1+Math.floor(Math.random()*10)).join(' '))
$('example').onclick=()=>setInput(defaultSeq)
$('hard').onclick=()=>setInput('9 10 1 5 6 9 7 7 2')
$('run').onclick=()=>{stop();if(ready()){step=9;draw()}}
$('reset').onclick=()=>{stop();if(ready()){step=0;draw()}}
$('next').onclick=()=>{stop();if(ready()){step=Math.min(step+1,9);draw()}}
$('pause').onclick=stop
$('play').onclick=()=>{
  stop();if(!ready())return
  if(step===9)step=0
  draw()
  timer=setInterval(()=>{step++;draw();if(step===9)stop()},700)
}
$('view').onclick=()=>{if(ready()){selected=Math.max(0,step-1);location.hash='attention'}}
list(c.N).forEach(i=>$('layer').add(new Option('第 '+(i+1)+' 层',i)))
$('layer').value=c.N-1
$('head').add(new Option('全部头均值','avg'))
list(c.h).forEach(i=>$('head').add(new Option('头 '+(i+1),i)))
function heat(){
  const {x,y,att}=data,t=$('type').value,h=$('head').value,A=att[t][$('layer').value]
  const m=h==='avg'?A[0].map((row,i)=>row.map((_,j)=>A.reduce((s,a)=>s+a[i][j],0)/A.length)):A[h]
  const labels=a=>['0·S',...a.map((v,i)=>(i+1)+'·'+v)]
  const src=labels(x),prefix=labels(y.slice(0,-1)),q=t==='enc'?src:prefix,k=t==='dec'?prefix:src
  const grid=$('heat')
  $('sample').textContent='输入　'+x.join(' ')+'　 →　输出　'+y.join(' ')
  $('explain').textContent={cross:'每一行用已生成前缀查询源序列，第 0 行用起始符预测第 1 个数字。',dec:'斜纹表示未来位置，因果掩码使这些权重为零。行号加一即预测步数。',enc:'每个输入位置都可以关注全部源位置，包括起始符。'}[t]
  grid.style.gridTemplateColumns='34px repeat('+k.length+',minmax(0,1fr))'
  grid.innerHTML='<span></span>'+k.map(v=>'<span class="axis">'+v+'</span>').join('')
  selected=Math.min(selected,q.length-1)
  function select(i){
    selected=i
    grid.querySelectorAll('button').forEach(el=>el.classList.toggle('selected',+el.dataset.r===i))
    $('bars').innerHTML='<b>Query '+q[i]+(t==='enc'?'':' → 预测 '+y[i])+'</b>'+bars(m[i],k)
  }
  m.forEach((row,i)=>{
    grid.insertAdjacentHTML('beforeend','<span>'+q[i]+'</span>')
    row.forEach((v,j)=>{
      const el=document.createElement('button'),masked=t==='dec'&&j>i
      el.dataset.r=i;el.dataset.c=j
      el.title='Q '+q[i]+' / K '+k[j]+'　'+(masked?'未来位置 · 屏蔽':v.toPrecision(9))
      el.setAttribute('aria-label',el.title)
      if(masked)el.className='mask'
      else{el.style.background=color(v);el.style.color=v>.55?'white':'#15315a'}
      el.textContent=masked?'×':$('values').checked?v.toFixed(2):''
      el.onfocus=el.onmouseenter=()=>{
        $('focus').textContent=el.title
        grid.querySelectorAll('button').forEach(a=>a.classList.toggle('glow',+a.dataset.r===i||+a.dataset.c===j))
      }
      el.onclick=()=>{el.onfocus();select(i)}
      grid.append(el)
    })
  })
  $('focus').textContent='悬停或点选格子查看精确权重'
  select(selected)
}
for(const id of ['type','layer','head','values'])$(id).onchange=()=>{selected=0;heat()}
function route(){
  stop()
  const id=['infer','attention'].includes(location.hash.slice(1))?location.hash.slice(1):'overview'
  if(id==='attention'&&!ready()){location.hash='infer';return}
  document.querySelectorAll('main>section').forEach(s=>s.hidden=s.id!==id)
  document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+id))
  if(id==='attention')heat()
  if(id==='infer'&&ready())draw()
  window.scrollTo(0,0)
}
window.onhashchange=route
route()
