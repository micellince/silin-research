# Silin 28 · 离线复现

> 以下完整复核命令使用[第 28–34 轮完整实验包](../../REPRODUCE.md)。仓库只保留部分中间数组。已解压完整包的读者可直接往下读。

先打开 [index.html](index.html)。两行彩条对应两人，每轮都可回看。切换传播步数能看到当时的中间信号。第 81、82、87、95 题分别展示旧习惯、新地点、旧店的最新进展和训练后才出现的物品。右上角可查看 32 组对照。详细解释见 [研究记录](../../../articles/28-35-prediction/28-episodes.md)。

## 复核已有结果

不需要模型或网络。使用 Python 3.12 和 NumPy，在本目录运行以下命令。

```sh
python3 -B verify.py
python3 -B viewer.py
```

也可以在安装 PyTorch 后运行 `python3 -B verify.py --full`。会重新训练 F 的五对网络并比较所有权重，不改已有权重。原机环境在 [environment.json](results/environment.json)。回放包中的 results/encoded.npz 是本次合成对话的冻结编码，足以重训全部主对照。

## 全量重跑

在副本目录操作，以保留第一次的计时和原始文件。版本记录见 requirements.txt。在本机，实验使用已经安装这些依赖的离线缓存环境。基础命令如下。

```sh
python3 -B lock.py
python3 -B network.py
python3 -B evaluate.py dev
python3 -B evaluate.py test
python3 -B followup.py
python3 -B spatial.py
```

原始语料、计划、打分代码及网络定义见 results/lock.json，评估入口与开发门限的额外校验见 results/pretest.sha256。重新生成 dev.json 后如环境差异令文件哈希改变，verify.py 会提醒。不同线性代数库在低精度量化边界可能产生差异，请保留原封包作对照。输出的 scores.npz 轴依次为种子与个体交替排列的 10 行、20 个评估问题、42 个按 bank.json 排序的候选。所有候选和问题均为合成数据。

## 编码、实测和自由输入

默认复用同项目 `research/20/.lab/bge`。也可用环境变量 SILIN_BGE 指定已有的本地模型目录。权重不随证据包重复分发。所用版本是 [Xenova/bge-small-zh-v1.5](https://huggingface.co/Xenova/bge-small-zh-v1.5/tree/75c43b069aac4d136ba6bc1122f995fedcfd2781)，将该版本的 onnx/model_quantized.onnx 命名为 model.onnx，与 tokenizer.json 放在一起。lab.py 在加载前验证两个文件的 SHA-256，不会自动下载。

```sh
python3 -B lab.py
python3 -B memory.py '明早那一杯，老样子就行。老样子是什么？' --side B
python3 -B memory.py --bench
python3 -B probes.py
python3 -B viewer.py
```

lab.py 重新编码语料，复算主结果时放在训练之前。probes.py 重建逐步回放数据并做改口对照。memory.py 只查询合成库，不读真实账号或私人记忆，也不写状态；为诊断拒答，仍会列出未采用的候选。计时使用预热后的单个个体，CLI 每次重启的总耗时更长。check-ui.cjs 是可选的离线页面检查，需 Node、Playwright 和本机 Chrome，可通过 CHROME 参数指定浏览器可执行文件。

## 数字如何理解

网络使用 144 个格点，每个格点有一个连续慢状态和一个对外三值信号。浮点组用 tanh。F 每人分配 3,600 个局部连接参数、1,296 个读出参数、1,296 个预测参数，合计 6,192 个 FP32 标量。三值以浮点张量模拟，未实现两位打包或加速内核。辅助头预测冻结 PCA 表征，未做目标网络自更新。三值查询的候选键也以相同阈值量化。具体计算式和梯度范围见 network.py 和 lab.py。

所有测试查询都从固定权重、第 80 轮末的慢状态独立读出。第 1–60 轮的训练后重演只展示拟合，不是在线逐轮学习曲线。干扰和新增记录本身不算检索题。空间和改口补充、固定与共用 Decoder 试验均在看到主结果后追加，不纳入事先锁定的对照。
