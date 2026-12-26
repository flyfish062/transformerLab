# Transformer Lab

**[在线体验 · Live Demo](https://flyfish062.github.io/transformerLab/) · [训练 Notebook](ModelArts_Transformer.ipynb) · [原始复现](notebooks/transformer_ZeroToDone.ipynb) · [MindSpore 验证](#跨框架验证)**

一个可以逐步观察 Transformer 如何复制数字序列的交互实验。模型由 PyTorch 手写实现，网页在浏览器本地加载训练权重、执行贪心解码并计算注意力，无需登录或安装 Python。

## 三分钟体验

1. **模型概览**　点选编码器、解码器和交叉注意力，查看张量维度和对应代码。
2. **序列推理**　输入 `3 8 2 5 7 4 9 6 2`，单步观察候选概率。切换到易错样本，观察模型如何把最后两位互换。
3. **注意力分析**　选择第 2 层，切换各头和均值。点击一行查看权重分布，再切到因果自注意力，观察未来位置如何被屏蔽。

离线使用时下载并解压仓库，双击 [web/index.html](web/index.html)。

## 模型与实测结果

| 参数量 | 编码器 / 解码器 | 注意力头 | Token 准确率 | 整序列准确率 |
| ---: | :---: | ---: | ---: | ---: |
| 43,947 | 2 / 2 | 4 | 99.79% | 98.80% |

[测试统计](results/evaluation.json) · [12 条失败样本](results/failures.json) · [前端数值对照](results/parity.json) · [原始代码来源](https://github.com/flyfish062/Deep-learning/blob/7ce6265a7a5475c533bacbb118c771f9bdddb66c/transformer_ZeroToDone.ipynb)

2026-12-26，Windows CPU，Python 3.10.20，PyTorch 2.12.0.dev20260408+cu128，NumPy 2.0.1。模型有 43,947 个参数，原始 20 轮，每轮 20 批，每批 80 条，种子 42。未调参。验证损失用教师强制，独立测试用种子 2026 贪心生成 9 步，只比较有效数字。8,981 / 9,000 个数字正确，988 / 1,000 条完全匹配。见 results/config.json、evaluation.json、loss.json 和 failures.json。

原始 Notebook 及中文注释保留在 notebooks。transformer.py 仅去掉末尾自动执行。架构参考 [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)。本次由 Codex 协助拆分 Notebook、编写训练评估、数值对照、网页、测试与部署配置。原示例只支持单条解码，lab.py 扩为批量并记录每步概率。仅去除位置 0 的开始符，保留普通 1。每个样本最后一次解码的输入为开始符加前八个实际预测。带因果掩码的完整矩阵包含全部九步的关注分布。

JavaScript 按原模型使用样本标准差和分母 std + 1e-6。网页只需要前十个位置编码。tests/check.js 比较 14 组完整输出、全部词表概率、三类所有层和头，含两组失败样本。预测完全一致，最大绝对误差分别为 8.98e-7、3.12e-7、2.48e-7、6.26e-7，阈值 1e-5。详见 results/parity.json。tests/ui.js 使用模拟 DOM 检查播放、暂停、重置、输入切换与 30 种矩阵组合。尚未完成真实浏览器布局与截图验收。

## 从头复现

在解压后的 TransformerLab 目录中使用 Python 3.10 和 Node.js 20 以上。下例为 Windows PowerShell。不同 PyTorch 版本可能改变训练结果。重新训练前另存要保留的 results 和 web。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python lab.py
.\.venv\Scripts\python prepare.py
node tests/check.js
node tests/ui.js
.\.venv\Scripts\python -m jupyterlab ModelArts_Transformer.ipynb
```

Notebook 可独立训练，不需要先跑脚本。修改源模块后用 python make_notebook.py 同步生成。常规内核连接受限时可使用 python tests/run_local.py 启动进程内内核。results/local.ipynb 保留本机执行输出。

## 跨框架验证

**6/6 通过** · [GitHub Actions 第 4 次运行](https://github.com/flyfish062/transformerLab/actions/runs/51968280607) · [当前部署的完整 JSON](https://flyfish062.github.io/transformerLab/comparison.json)

Windows CPU 上的 PyTorch 2.12.0.dev20260408+cu128 生成基准。GitHub Actions 在 Ubuntu CPU 上使用 Python 3.10、MindSpore 2.11.0 和 NumPy 1.26.4 读取相同的 results/inputs.npz。六组注意力权重最大绝对误差为 5.96e-7，输出最大绝对误差为 1.85e-6。真实模型第 2 层第 9 步的四个头，权重最大绝对误差为 5.36e-7。

[首次尝试](https://github.com/flyfish062/transformerLab/actions/runs/51967054667)遇到 NumPy 2.2.6 与 MindSpore 二进制扩展不兼容。固定 NumPy 版本后通过，未调整容差。在单独的 Python 3.10 Linux 环境运行 `python -m pip install numpy==1.26.4 mindspore==2.11.0` 和 `python compare.py` 即可复测。

无掩码、因果、填充、多头广播、异长交叉和真实投影均比较缩放分数、掩码后分数、权重及输出，记录最大误差、平均误差、MSE、allclose 和行和、屏蔽检查。atol 和 rtol 均为 1e-5。真实样本取解码器第 2 层第 9 步，Q 为 [1,4,9,8]，K/V 为 [1,4,10,8]。第 1 头用于图示。

## ModelArts 上传

1. 从[华为云文档](https://support.huaweicloud.com/modelarts/)进入 ModelArts 控制台，在开发环境中查找 Notebook。当前区域镜像、配额及费用未核实。优先使用已有 CPU 实例，若需付费，先确认费用和自动停止设置。
2. 选择支持 PyTorch 的 Python 环境，建议 Python 3.10 和 PyTorch 2.2 以上。上传仓库压缩包，在新目录解压，打开根目录 ModelArts_Transformer.ipynb。首先执行环境检查，确认依赖与设备，再重启内核运行全部单元。缺少 MindSpore 时按上节分环境验证。
3. 保存执行后的 Notebook、results、web.zip。截图保留页面 URL、镜像、设备、版本、训练和验证输出，遮盖账号、签名和令牌。下载完成后停止实例，检查存储费用。

## GitHub Pages

每次推送到 main 或手动运行 Transformer Lab 工作流，都会执行前端对照、界面事件测试和六组 MindSpore 验证。全部通过后自动发布 web 目录及 comparison.json。网页展示的是离线验证结果，浏览器端的序列预测仍由 JavaScript 实时计算。
