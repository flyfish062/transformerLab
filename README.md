# Transformer Lab

**[在线体验 · Live Demo](https://flyfish062.github.io/transformer-lab/) · [训练 Notebook](ModelArts_Transformer.ipynb) · [原始复现](notebooks/transformer_ZeroToDone.ipynb) · [MindSpore 验证](#跨框架验证)**

一个可以逐步观察 Transformer 如何复制数字序列的交互实验。模型由 PyTorch 手写实现，网页在浏览器本地加载训练权重、执行贪心解码并计算注意力，无需登录或安装 Python。

## 三分钟体验

1. **模型概览**　点选编码器、解码器和交叉注意力，查看张量维度和对应代码。
2. **训练**　切换轮次或播放演进。上方展示每轮结束时固定样本在正确前缀下的实测预测与逐位交叉熵，见 [trace.json](results/trace.json)。下方展示整轮训练和验证的平均损失，见 [loss.json](results/loss.json)。
3. **推理**　点击“示例”后单步观察候选概率。选择“易错样本”会自动定位到独立测试中首条失败序列的第一处错误。当前模型在第 8 步把 7 预测成了 2。
4. **注意力**　从推理页进入矩阵，查看第 2 层交叉注意力的四头均值。当前预测和最关注的输入同时显示位置与数字。通过“更多”切换层、头和数值，或切到因果自注意力检查未来位置。
5. **MindSpore**　切换屏蔽位置，查看两种掩码写法如何产生相同权重。下方展示真实模型的对照结果，可下载完整的六组验证数据。

离线使用时下载并解压仓库，双击 [web/index.html](web/index.html)。离线包包含模型、逐轮预测、Notebook 和与权重匹配的验证结果。GitHub 和原始实现链接需要联网。

## 模型与实测结果

| 参数量 | 编码器 / 解码器 | 注意力头 | Token 准确率 | 整序列准确率 |
| ---: | :---: | ---: | ---: | ---: |
| 43,947 | 2 / 2 | 4 | 99.79% | 98.80% |

[测试统计](results/evaluation.json) · [12 条失败样本](results/failures.json) · [前端数值对照](results/parity.json) · [原始代码来源](https://github.com/flyfish062/Deep-learning/blob/7ce6265a7a5475c533bacbb118c771f9bdddb66c/transformer_ZeroToDone.ipynb)

2026-12-26，Windows CPU，Python 3.10.20，PyTorch 2.12.0.dev20260408+cu128，NumPy 2.0.1。模型有 43,947 个参数，原始 20 轮，每轮 20 批，每批 80 条，种子 42。未调参。验证损失用教师强制，独立测试用种子 2026 贪心生成 9 步，只比较有效数字。8,981 / 9,000 个数字正确，988 / 1,000 条完全匹配。见 results/config.json、evaluation.json、loss.json 和 failures.json。

原始 Notebook 及中文注释保留在 notebooks。transformer.py 仅去掉末尾自动执行。架构参考 [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)。本次由 Codex 协助拆分 Notebook、编写训练评估、数值对照、网页、测试与部署配置。原示例只支持单条解码，lab.py 扩为批量并记录每步概率。仅去除位置 0 的开始符，保留普通 1。每个样本最后一次解码的输入为开始符加前八个实际预测。带因果掩码的完整矩阵包含全部九步的关注分布。

JavaScript 按原模型使用样本标准差和分母 std + 1e-6。网页只需要前十个位置编码。tests/check.js 比较 14 组完整输出、全部词表概率、三类所有层和头，含两组失败样本。预测完全一致，最大绝对误差分别为 8.98e-7、3.12e-7、2.48e-7、6.26e-7，阈值 1e-5。详见 results/parity.json。tests/ui.js 使用模拟 DOM 检查播放、暂停、重置、输入切换与 30 种矩阵组合。已用 Chrome 在 320、390、768 和 1366 像素宽度下检查页面切换、样本定位、掩码与文件下载。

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

**6/6 通过** · [当前运行记录](https://github.com/flyfish062/transformer-lab/actions/workflows/transformer-lab.yml) · [离线验证数据](results/comparison.json) · [原仓库验证记录](https://github.com/flyfish062/transformerLab/actions/runs/52107071832) · [当前部署的完整 JSON](https://flyfish062.github.io/transformer-lab/comparison.json)

Windows CPU 上的 PyTorch 2.12.0.dev20260408+cu128 生成基准。GitHub Actions 在 Ubuntu CPU 上使用 Python 3.10、MindSpore 2.11.0 和 NumPy 1.26.4 读取相同的 results/inputs.npz。六组注意力权重最大绝对误差为 5.96e-7，输出最大绝对误差为 1.85e-6。真实模型第 2 层第 9 步的四个头，权重最大绝对误差为 5.36e-7。

[首次尝试](https://github.com/flyfish062/transformerLab/actions/runs/51967054667)遇到 NumPy 2.2.6 与 MindSpore 二进制扩展不兼容。固定 NumPy 版本后通过，未调整容差。在单独的 Python 3.10 Linux 环境运行 `python -m pip install numpy==1.26.4 mindspore==2.11.0` 和 `python compare.py` 即可复测。

无掩码、因果、填充、多头广播、异长交叉和真实投影均比较缩放分数、掩码后分数、权重及输出，记录最大误差、平均误差、MSE、allclose 和行和、屏蔽检查。atol 和 rtol 均为 1e-5。真实样本取解码器第 2 层第 9 步，Q 为 [1,4,9,8]，K/V 为 [1,4,10,8]。第 1 头用于图示。

## 离线打包

在项目目录执行 `python package_lab.py`。脚本核对 Notebook 和六组验证结果，更新项目内的 `web.zip`、上级目录的 `TransformerLab.html`、`TransformerLab.zip` 和 `TransformerLab-public.zip`。公开包不包含本机执行记录。重新训练后，若权重或验证输入信息发生变化，请先重新执行跨框架验证。

## ModelArts 上传

1. 从[华为云文档](https://support.huaweicloud.com/modelarts/)进入 ModelArts 控制台，在开发环境中查找 Notebook。当前区域镜像、配额及费用未核实。优先使用已有 CPU 实例，若需付费，先确认费用和自动停止设置。
2. 选择支持 PyTorch 的 Python 环境，建议 Python 3.10 和 PyTorch 2.2 以上。上传仓库压缩包，在新目录解压，打开根目录 ModelArts_Transformer.ipynb。首先执行环境检查，确认依赖与设备，再重启内核运行全部单元。缺少 MindSpore 时按上节分环境验证。
3. 保存执行后的 Notebook、results、web.zip。截图保留页面 URL、镜像、设备、版本、训练和验证输出，遮盖账号、签名和令牌。下载完成后停止实例，检查存储费用。

## GitHub Pages

每次推送到 main 或手动运行 Transformer Lab 工作流，都会执行前端对照、界面事件测试和六组 MindSpore 验证。全部通过后自动发布 web 目录及 comparison.json。网页展示的是离线验证结果，浏览器端的序列预测仍由 JavaScript 实时计算。
