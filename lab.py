from transformer import *
from pathlib import Path
import numpy as np
import os, json, platform, hashlib

R = Path('results')
W = Path('web')
for folder in (R,W):
    folder.mkdir(exist_ok=True)
cfg = dict(N=2,d_model=32,d_ff=64,h=4,dropout=0.1)
device = os.getenv('LAB_DEVICE','cpu')
torch.set_num_threads(2)
def build():
    torch.manual_seed(42)
    return make_model(11,11,**cfg).to(device)

def save(path,obj,prefix=''):
    Path(path).write_text(prefix+json.dumps(obj,ensure_ascii=False,allow_nan=False),'utf8')

def train(m):
    opt=torch.optim.Adam(m.parameters(),lr=.5,betas=(.9,.98),eps=1e-9)
    sched=LambdaLR(opt,lambda step:rate(step,32,1.,400))
    loss=SimpleLossCompute(m.generator,LabelSmoothing(11,0))
    def batches(n):
        for b in data_gen(11,80,n):
            x=b.src.to(device)
            yield Batch(x,x)
    history=[]
    # 每轮用同一条真值前缀做教师强制评估，不消耗训练随机数。
    example=[3,8,2,5,7,4,9,6,2]
    seq=torch.tensor([[1,*example]],device=device)
    probe=Batch(seq,seq)
    trace=[]
    for epoch in range(20):
        m.train()
        a=run_epoch(batches(20),m,loss,opt,sched)[0]
        with torch.no_grad():
            m.eval()
            b=run_epoch(batches(5),m,loss,opt,sched,'eval')[0]
            logp=m.generator(m(probe.src,probe.tgt,probe.src_mask,probe.tgt_mask))[0]
            best,pred=logp.max(dim=-1)
            nll=-logp.gather(1,probe.tgt_y[0,:,None]).squeeze(1)
            trace.append(dict(pred=pred.tolist(),confidence=best.exp().tolist(),loss=nll.tolist()))
        history.append([epoch+1,float(a),float(b)])
        print(epoch+1,round(float(a),5),round(float(b),5))
    save(R/'loss.json',history)
    save(R/'trace.json',dict(x=example,epochs=trace))
    torch.save(m.state_dict(),R/'transformer.pth')
    restored=build()
    restored.load_state_dict(torch.load(R/'transformer.pth',map_location=device,weights_only=True))
    return restored.eval()

@torch.inference_mode()
def decode(m,x):
    m.eval()
    src=torch.cat([torch.ones_like(x[:,:1]),x],1)
    mask=(src!=0).unsqueeze(1)
    memory=m.encode(src,mask)
    y=src[:,:1]
    probs=[]
    for i in range(9):
        z=m.decode(memory,mask,y,subsequent_mask(i+1).to(device))
        log=m.generator(z[:,-1])
        probs.append(log.exp())
        y=torch.cat([y,log.argmax(-1,keepdim=True)],1)
    return y[:,1:],torch.stack(probs,1)

def sample(m,x):
    y,p=decode(m,torch.tensor([x],device=device))
    att={}
    for name,stack,key in [('enc',m.encoder,'self_attn'),('dec',m.decoder,'self_attn'),('cross',m.decoder,'src_attn')]:
        a=torch.stack([getattr(layer,key).attn[0] for layer in stack.layers])
        assert torch.allclose(a.sum(-1),torch.ones_like(a[...,0]))
        if name=='dec':
            assert not a.triu(1).any()
        att[name]=a.tolist()
    return dict(x=x,y=y[0].tolist(),p=p[0].tolist(),att=att)

def evaluate(m):
    x=torch.randint(1,11,(1000,9),generator=torch.Generator().manual_seed(2026)).to(device)
    y=torch.cat([decode(m,s)[0] for s in x.split(100)])
    hit=x==y
    ok=hit.all(1)
    save(R/'failures.json',[dict(index=i,x=x[i].tolist(),y=y[i].tolist()) for i in range(len(x)) if not ok[i]])
    stats=dict(samples=len(x),test_seed=2026,tokens=int(hit.sum()),exact=int(ok.sum()))
    print(stats)
    save(R/'evaluation.json',stats)
    cases=[[3,8,2,5,7,4,9,6,2],[1]*9,[10]*9,[1,10,1,2,1,3,1,4,1]]+x[:8].tolist()+x[~ok][:2].tolist()
    save(R/'reference.json',[sample(m,s) for s in cases])
    return stats

def export(m,stats):
    weights={k:(v[:,:10] if k.endswith('.pe') else v).tolist() for k,v in m.state_dict().items()}
    uid=hashlib.sha256(json.dumps(weights).encode()).hexdigest()
    info=dict(**cfg,id=uid,V=11,bos=1,pad=0,values=list(range(1,11)),length=9,seed=42,
        epochs=20,batch=80,steps=20,validation_steps=5,warmup=400,lr=.5,betas=[.9,.98],eps=1e-9,smoothing=0,
        params=sum(p.numel() for p in m.parameters()),device=device,system=platform.system(),
        python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
        cloud_hint=any(k.startswith('MA_') for k in os.environ),stats=stats)
    save(R/'config.json',info)
    def read(name):
        return json.loads((R/name).read_text('utf8'))
    failures=read('failures.json')
    save(W/'model.js',dict(info=info,weights=weights,history=read('loss.json'),
        trace=read('trace.json'),failure=failures[0]['x'] if failures else None),'globalThis.model=')
    return info

if __name__=='__main__':
    model=train(build())
    export(model,evaluate(model))
