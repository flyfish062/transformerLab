function parseInput(s){
  const parts=s.trim().split(/[\s,，]+/)
  if(parts.some(v=>!/^\d+$/.test(v))) throw Error("请输入整数，用空格或逗号分隔")
  if(parts.length!==9) throw Error("需要 9 个数字，当前有 "+parts.length+" 个")
  if(parts.some(v=>+v<1||+v>10)) throw Error("每个数字须在 1 到 10 之间")
  return parts.map(Number)
}
function infer(x){
  const {weights:w,info:c}=model, D=c.d_model, H=c.h, d=D/H
  const range=n=>Array.from({length:n},(_,i)=>i)
  const sum=a=>a.reduce((s,v)=>s+v,0)
  function dot(a,b){
    let s=0
    for(let i=0;i<a.length;i++)s+=a[i]*b[i]
    return s
  }
  function soft(a){
    const max=Math.max(...a), e=a.map(v=>Math.exp(v-max)), z=sum(e)
    return e.map(v=>v/z)
  }
  const linear=(a,k)=>a.map(row=>w[k+'.weight'].map((v,i)=>dot(row,v)+w[k+'.bias'][i]))
  const embed=(a,k)=>a.map((v,i)=>w[k+'.0.lut.weight'][v].map((t,j)=>t*Math.sqrt(D)+w[k+'.1.pe'][0][i][j]))
  function norm(a,k){
    return a.map(row=>{
      const m=sum(row)/D, std=Math.sqrt(sum(row.map(v=>(v-m)**2))/(D-1))
      return row.map((v,i)=>w[k+'.a_2'][i]*(v-m)/(std+1e-6)+w[k+'.b_2'][i])
    })
  }
  const att={enc:[],dec:[],cross:[]}
  function stack(a,name,memory){
    const decoder=!!memory
    for(let l=0;l<c.N;l++){
      const base=name+'.layers.'+l+'.'
      function residual(i,f){
        const z=f(norm(a,base+'sublayer.'+i+'.norm'))
        a=a.map((r,t)=>r.map((v,j)=>v+z[t][j]))
      }
      function attention(q,kv,type){
        const k=base+(type==='cross'?'src_attn':'self_attn')+'.linears.'
        const [Q,K,V]=[q,kv,kv].map((v,i)=>linear(v,k+i))
        const rows=q.map(()=>[])
        att[type][l]=range(H).map(h=>{
          const split=r=>r.slice(h*d,h*d+d), keys=K.map(split)
          return Q.map((r,i)=>{
            const query=split(r)
            const p=soft(keys.map((key,j)=>type==='dec'&&j>i?-1e9:dot(query,key)/Math.sqrt(d)))
            for(let j=h*d;j<(h+1)*d;j++)rows[i].push(sum(p.map((v,t)=>v*V[t][j])))
            return p
          })
        })
        return linear(rows,k+3)
      }
      residual(0,z=>attention(z,z,decoder?'dec':'enc'))
      if(decoder)residual(1,z=>attention(z,memory,'cross'))
      residual(decoder?2:1,z=>linear(linear(z,base+'feed_forward.lin_1').map(r=>r.map(v=>Math.max(v,0))),base+'feed_forward.lin_2'))
    }
    return norm(a,name+'.norm')
  }
  const memory=stack(embed([c.bos,...x],'src_embed'),'encoder'), y=[], p=[]
  for(let i=0;i<c.length;i++){
    const z=stack(embed([c.bos,...y],'tgt_embed'),'decoder',memory)
    const prob=soft(linear([z[i]],'generator.proj')[0])
    p.push(prob)
    y.push(prob.indexOf(Math.max(...prob)))
  }
  return {x,y,p,att}
}
if(typeof module!=='undefined')module.exports={infer,parseInput}
