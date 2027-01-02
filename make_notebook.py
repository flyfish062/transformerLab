from pathlib import Path
import nbformat as nb
from nbformat.v4 import new_notebook,new_markdown_cell,new_code_cell
import shutil, base64

doc=new_notebook()
def add(title,src):
    doc.cells.extend([new_markdown_cell(title),new_code_cell(src.strip())])
def read(f):
    return Path(f+'.py').read_text('utf8').split("if __name__==")[0]

add("""# Transformer Lab ｜ 交互式可视化实验平台
[原始手写实现](https://github.com/flyfish062/Deep-learning/blob/7ce6265a7a5475c533bacbb118c771f9bdddb66c/transformer_ZeroToDone.ipynb) · [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)

在项目根目录打开，按顺序执行。需要 PyTorch、NumPy、Matplotlib 和 IPython。权重与结果写入 results，页面数据写入 web。单独上传本文件也可训练和画图，完整网页需上传项目包。重新执行会替换同名实验输出。""",
"""import sys, platform, os, torch, numpy as np, matplotlib
from pathlib import Path
from IPython.display import display, FileLink, HTML
print(platform.system(),platform.machine(),sys.version,torch.__version__,np.__version__,matplotlib.__version__)
print('CUDA',torch.cuda.is_available(),'ModelArts 环境变量线索',any(k.startswith('MA_') for k in os.environ))
print('请单独记录控制台镜像及规格，环境变量不能证明云端运行。')""")
lab=read('lab').replace('from transformer import *','')
add("## 1　实验配置\n默认使用 CPU，设置 LAB_DEVICE=cuda 可选用支持的 GPU。训练种子 42，测试种子 2026。",lab.split('def train')[0]+"\nprint(cfg,device)")
s=read('transformer')
cuts=['import math','# 第二部分','# 多头注意力"','# 第三部分','#第四步','#第五步','# 第7步','#第9步','#第10步','# 第11步']
ix=[s.index(i) for i in cuts]+[s.index('# 简单样例')]
for i,title in enumerate(['模块复制与因果掩码',r'缩放点积注意力　$\mathrm{softmax}(QK^\top/\sqrt{d_k}+M)V$','多头投影与拼接','前馈、词嵌入与位置编码','Pre-LN 和残差','编码器与解码器','生成器与模型工厂','批次与错位标签','Noam 学习率与标签平滑','数据、贪心生成与训练循环']):
    add(f'## {i+2}　{title}',s[ix[i]:ix[i+1]])
add('## 12　构建模型\n0 用于填充，位置 0 的 1 表示开始，其余 1 为有效数据。',"""model=build()
print(sum(p.numel() for p in model.parameters()),'parameters')""")
add('## 13　训练、保存与重新加载\n输出轮次、训练损失和验证损失。每轮结束后，记录固定样本在正确前缀下的预测、置信度与逐位交叉熵。', 'def train'+lab.split('def train')[1].split('@torch.inference_mode')[0]+'\nmodel=train(model)')
add('## 14　独立评估与网页导出\n逐步贪心解码。最后一次前向包含真实生成的前八位与起始符，恰好对应九个预测位置。', '@torch.inference_mode'+lab.split('@torch.inference_mode')[1]+"""
stats=evaluate(model)
info=export(model,stats)
print('Token',stats['tokens']/9000,'Exact',stats['exact']/1000,info['id'])""")
add('## 15　三种注意力\n修改 x、layer 和 head 后重跑本格。层与头从 0 开始，head=None 取平均值。斜纹区域对应未来位置。',"""import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
def show_attention(x,layer=1,head=None):
    s=sample(model,x)
    print('Input',x,'Prediction',s['y'])
    labels=lambda t:['0:S']+[f'{i+1}:{v}' for i,v in enumerate(t)]
    src,tgt=labels(x),labels(s['y'][:-1])
    fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    for ax,(name,layers) in zip(axes,s['att'].items()):
        a=np.array(layers[layer])
        im=ax.imshow(a.mean(0) if head is None else a[head],vmin=0,vmax=1,cmap='Blues')
        q,k=(src if name=='enc' else tgt),(tgt if name=='dec' else src)
        ax.set_xticks(range(len(k)),k,rotation=60)
        ax.set_yticks(range(len(q)),q)
        ax.set(title=name,xlabel='Key',ylabel='Query')
        if name=='dec':
            for i in range(9):
                for j in range(i+1,9):
                    ax.add_patch(Rectangle((j-.5,i-.5),1,1,hatch='///',edgecolor='silver',facecolor='white'))
    fig.colorbar(im,ax=axes)
    plt.show()
show_attention([3,8,2,5,7,4,9,6,2],layer=1,head=None)""")
prep=read('prepare').replace('from lab import *','').replace('import transformer','transformer=sys.modules[__name__]').replace('captured=[]','original=attention\n            captured=[]').replace('return attention(q,key,v,mask,dropout)','return original(q,key,v,mask,dropout)')
add('## 16　捕获真实投影和构建六组输入',prep+'\nprepare(model,info)')
add('## 17　MindSpore 数值对照\n若当前内核缺少 MindSpore，可将 results/inputs.npz 和 compare.py 带到另一环境运行，再把 comparison.json 放回 results，重跑下一格。',read('compare')+"""
import importlib.util
if importlib.util.find_spec('mindspore'):
    compare()
else:
    print('本内核未运行 MindSpore。已生成 results/inputs.npz，下一格检查是否有匹配的历史结果。')""")
add('## 18　离线验证结果\n真实交叉注意力第 2 层第 1 头。前两图使用相同色标。',"""path=R/'comparison.json'
report=json.loads(path.read_text('utf8')) if path.exists() else {}
with np.load(R/'inputs.npz',allow_pickle=False) as inputs:
    metadata=json.loads(str(inputs['metadata']))
if all(report.get(k)==v for k,v in metadata.items()):
    save(W/'comparison.js',report,'globalThis.comparison=')
    print({k:v for k,v in report.items() if k!='maps'})
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for i,(ax,a,title) in enumerate(zip(axes,report['maps'],['PyTorch','MindSpore','Absolute error'])):
        im=ax.imshow(a,cmap='Blues' if i<2 else 'magma',vmin=0,vmax=1 if i<2 else None)
        ax.set_title(title)
        fig.colorbar(im,ax=ax)
    plt.show()
else:
    print('当前模型没有匹配的对照结果')""")
add('## 19　打开交互系统\n若平台限制脚本，下载 web.zip 并解压，双击 index.html。',"""import shutil
if (W/'index.html').exists():
    shutil.make_archive('web','zip','web')
    display(FileLink('web/index.html'),FileLink('web.zip'))
else:
    print('上传项目包的 web 文件夹即可打开完整网页。')""")
for i,cell in enumerate(doc.cells):
    cell.id=f'lab-{i:02}'
nb.write(doc,'ModelArts_Transformer.ipynb')
shutil.copyfile('ModelArts_Transformer.ipynb','web/ModelArts_Transformer.ipynb')
# file:// 下浏览器可能忽略相邻文件的 download 属性。
payload=base64.b64encode(Path('ModelArts_Transformer.ipynb').read_bytes()).decode('ascii')
Path('web/notebook.js').write_text(
    "if(location.protocol==='file:')document.getElementById('notebook').href="
    "'data:application/octet-stream;base64,"+payload+"'",'ascii')
if __name__=='__main__' and '--run' in __import__('sys').argv:
    from nbclient import NotebookClient
    NotebookClient(doc,timeout=240,kernel_name='python3').execute()
    nb.write(doc,'results/local.ipynb')
