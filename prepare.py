from lab import *
from unittest.mock import patch
import transformer

@torch.inference_mode()
def prepare(m,info):
    rng=np.random.default_rng(42)
    files={}
    names=['plain','causal','padding','broadcast','cross','trained']
    for i,name in enumerate(names):
        b,h,n,k=2,4 if i>=3 else 1,5,7 if i==4 else 5
        rand=lambda t:torch.from_numpy(rng.standard_normal((b,h,t,8)).astype('float32'))
        q,key,v=rand(n),rand(k),rand(k)
        mask=None
        if i==1:
            mask=subsequent_mask(n)
        elif i>1:
            mask=torch.arange(k)[None,None,None,:]<torch.tensor([k-1,k-2])[:,None,None,None]
        if i==5:
            # 最后一次调用是第九步、末层交叉注意力。截取投影并分头后的输入。
            captured=[]
            def capture(q,key,v,mask=None,dropout=None):
                captured[:]=[q,key,v,mask]
                return attention(q,key,v,mask,dropout)
            with patch.object(transformer,'attention',capture):
                s=sample(m,[3,8,2,5,7,4,9,6,2])
            q,key,v,mask=[t.cpu() for t in captured]
            assert torch.equal(attention(q,key,v,mask)[1][0],torch.tensor(s['att']['cross'][-1])) or device!='cpu'
        raw=q@key.transpose(-1,-2)/math.sqrt(q.size(-1))
        out,weights=attention(q,key,v,mask)
        masked=raw if mask is None else raw.masked_fill(~mask,-1e9)
        for label,t in dict(q=q,k=key,v=v,raw=raw,masked=masked,weights=weights,out=out,mask=mask).items():
            if t is not None:
                files[name+'_'+label]=t.numpy()
    files['metadata']=json.dumps(dict(names=names,id=info['id'],torch=info['torch'],device='CPU',
        input=s['x'],generated=s['y'],source='decoder.layers.1.src_attn / step 9 / heads 1–4'))
    np.savez(R/'inputs.npz',**files)
    # 可复用同一份模型、同一批输入的历史验证结果。换模型后不能展示旧报告。
    path=R/'comparison.json'
    report=json.loads(path.read_text('utf8')) if path.is_file() else {}
    metadata=json.loads(files['metadata'])
    if not all(report.get(k)==v for k,v in metadata.items()):
        report=None
    save(W/'comparison.js',report,'globalThis.comparison=')

if __name__=='__main__':
    m=build()
    m.load_state_dict(torch.load(R/'transformer.pth',map_location=device,weights_only=True))
    prepare(m,json.loads((R/'config.json').read_text('utf8')))
