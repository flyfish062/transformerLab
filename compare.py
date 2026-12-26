"""可在只有 MindSpore 和 NumPy 的第二环境执行。"""
from pathlib import Path
import json, math
import numpy as np

def ms_attention(q,k,v,mask):
    from mindspore import ops, Tensor
    q,k,v=map(Tensor,(q,k,v))
    raw=ops.matmul(q,ops.transpose(k,(0,1,3,2)))/math.sqrt(q.shape[-1])
    masked=raw
    if mask is not None:
        keep=ops.broadcast_to(Tensor(mask),raw.shape)
        masked=ops.where(keep,raw,ops.ones_like(raw)*(-1e9))
    p=ops.softmax(masked,axis=-1)
    return dict(raw=raw,masked=masked,weights=p,out=ops.matmul(p,v))

def check(p,mask):
    blocked=0. if mask is None else float(np.max(np.abs(p[~np.broadcast_to(mask,p.shape)]),initial=0))
    row=float(np.max(np.abs(p.sum(-1)-1)))
    return dict(row=row,blocked=blocked,ok=blocked==0 and row<=1e-5)

def compare():
    import mindspore as ms
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target='CPU')
    data=np.load('results/inputs.npz',allow_pickle=False)
    report=json.loads(str(data['metadata']))
    report.update(mindspore=ms.__version__,dtype='float32',atol=1e-5,rtol=1e-5,cases=[])
    for name in report['names']:
        get=lambda k:data.get(name+'_'+k)
        q,k,v,mask=map(get,['q','k','v','mask'])
        case=dict(name=name,shapes=[a.shape if a is not None else None for a in (q,k,v,mask)],metrics={})
        for key,t in ms_attention(q,k,v,mask).items():
            a,b=get(key),t.asnumpy()
            assert a.shape==b.shape and a.dtype==b.dtype==np.float32
            delta=np.abs(a-b)
            case['metrics'][key]=dict(max=float(delta.max()),mean=float(delta.mean()),mse=float((delta**2).mean()),
                ok=bool(np.allclose(a,b,atol=1e-5,rtol=1e-5)))
            if key=='weights':
                case.update(pt=check(a,mask),ms=check(b,mask))
                if name=='trained':
                    report['maps']=[z[0,0].tolist() for z in (a,b,delta)]
        case['ok']=all(x['ok'] for x in [*case['metrics'].values(),case['pt'],case['ms']])
        print(name,case['ok'],case['metrics'])
        report['cases'].append(case)
    s=json.dumps(report,allow_nan=False)
    Path('results/comparison.json').write_text(s,'utf8')
    Path('web').mkdir(exist_ok=True)
    Path('web/comparison.js').write_text('globalThis.comparison='+s,'utf8')
    return report

if __name__=='__main__':
    compare()
