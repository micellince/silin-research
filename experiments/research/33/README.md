# Silin 33 · 复现黑盒尺寸对照

> 以下完整复核命令使用[第 28–34 轮完整实验包](../../REPRODUCE.md)。仓库只保留部分中间数组。已解压完整包的读者可直接往下读。

[中文报告](../../../articles/28-35-prediction/33-size.md)和[主实验计划](PLAN.md)配合阅读。保留压缩包内的相对目录。实验从本地合成问答的编码缓存开始，不下载模型，不需要联网、LLM、Guard 或项目数据库。

本机使用 Python 3.12.13、NumPy 1.26.4、PyTorch 2.6.0、Apple Silicon CPU 单线程。进入 research/33 后运行。脚本用断言核验结果，运行时请保留断言。无需重新生成第 28、30、31、32 轮的材料。

```sh
# 仅依赖 NumPy。独立复算原始快照的整图归属、平手和按主题置换。
python3 -B audit33.py

# 加装 PyTorch 后，核对输入指纹、保存的快照、各观测方式及两套距离算法。
python3 -B verify33.py

# 另在临时目录从零训练七种尺寸。精确比对 70 个数组和计时之外的元数据。
python3 -B verify33.py --refit

# 复跑两项补充对照。已有输出会逐项比对。
python3 -B controls33.py
python3 -B transfer33.py
```

同一环境下可逐格核验。跨平台计算中的微小浮点差异可能改变阈值附近的三值输出。若只想重新训练一个尺寸，可指定全新的目录，例如 `python3 -B run33.py --seal --out rerun --sides 9`。原始输入列表及 SHA-256 在 results/inputs.json，训练脚本拒绝覆盖已有数组。

## 读数据

- box33.py 定义输入适配、黑盒、训练和两种次序的独立测试。run33.py 负责封存、主对照和计时。每个 n*.npz 都有训练、冻结初值、清空暂存等条件。n*.json 是模型参数统计、损失、计时。
- 快照轴为 10 × 128 × n²。第一轴按种子 19、71、233、509、997 各配甲乙。第二轴按 2 种顺序 × 32 主题 × 2 个问题展开。ref 用第 31 轮题材建立参照，live 用第 32 轮另一套题材测试。lag8 在两句后插入八轮固定闲聊，仍用原参照。
- measure33.py 将原始测量写到 measurements.json。projection81 是 12 次共同随机三值投影的均值，sample81 和 sample4 是 32 次随机抽格的均值。audit33.py 独立用整数运算复算平方距离，置换只作描述性对照。比例用 0 到 1 存储。
- controls33.py 不训练，固定输入码与空起点，只循环交换每对第二人的初始权重。输出 controls.json。transfer33.py 将每对共同的权重种子增加 40000，沿用原输入码，重学原经历。旧的 zero_ref 与新图 transfer*.npz 比较，结果见 transfer.json 和 verify33.py 复算的 transfer_views.json。
- 这里的 81 格是固定观测方式，没有训练中继或决策网络。报告中讨论的个体差异只指两份合成历史引出的可重复反应。
