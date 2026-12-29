# Silin 30 · 预测快照和个人 Memory

> 以下完整复核命令使用[第 28–34 轮完整实验包](../../REPRODUCE.md)。仓库只保留部分中间数组。已解压完整包的读者可直接往下读。

[研究记录](../../../articles/28-35-prediction/30-prediction.md) · [实验计划](PLAN.md) · [网络](model.py) · [个人入口](personal.py) · [主测](results/assessment.json) · [顺序测试](results/challenge.json) · [逐层差异](results/diagnostics.json)

第 30 轮是独立研究实现。没有安装守护、连接真实会话、写现有 Home、自动注入或代替原有 Memory 命令。所有示例人物、经历和评估数据都是虚构的。

## 先重放

在本目录运行。保留相邻的 28 和 29 子目录，离线包已带齐所需文件。原机环境为 Python 3.12.13、NumPy 1.26.4、CPU PyTorch 2.6.0。冻结向量足以复查和重训，不需要 BGE 或云服务。

```sh
python3 -B verify.py
python3 -B reproduce.py
```

第一条检查主锁、训练后证据、重放、预测和个人存储。第二条在临时副本从头训练，逐个张量比对所有权重和结果。原机使用单线程，其他线性代数库的 SVD 和边界舍入可能改变三值结果。不要在原目录重写已锁定的证据。

如需输入新句子，使用项目已有的本地编码器。路径和两项哈希见 [lab.py](../28/lab.py)。预期目录是本项目研究 20 的 .lab/bge，或者通过 SILIN_BGE 指定 model.onnx 和 tokenizer.json 所在的目录。原机使用 tokenizers 0.21.4、onnxruntime 1.32.0。模型本体不随压缩包分发。程序不会下载模型。可运行 `python3 -B verify.py --encoder` 同时逐句核对新增的冻结输入。

## 从没有个人记录的个体开始

```sh
person="./memory30-example"
python3 -B personal.py "$person" init
python3 -B personal.py "$person" commit '拍照的地方定在灯塔。' '记下了。' --remember
python3 -B personal.py "$person" commit '拍照的地方改到小山坡。' '明白了。' --remember
python3 -B personal.py "$person" recall '这回布景最后定了哪个地方？' --trace
python3 -B personal.py "$person" teach '这回布景最后定了哪个地方？' 2
python3 -B personal.py "$person" recall '这回布景最后定了哪个地方？'
python3 -B personal.py "$person" open 2
python3 -B personal.py "$person" status
```

默认复制 mixed_birth 的种子 19。这个出生版本见过课程和冻结的公共投影，尚未见过两人的个人训练标签。可用 `init --course birth` 切换到只练顺序的预训练。目录必须全新，已存在会拒绝覆盖。每个目录一份 SQLite，模型权重、慢更新教师、个人状态与本人的记忆原文保存在一起，重启可继续。只打开自己可信的实验目录。记录为本地明文，命令行参数也可能进入 shell 历史。只用非敏感实验文字，本地编码限每条 192 个 token（含特殊标记）。

- `commit` 接受一轮已经发生的问答，用真实的后半轮训练当前编码层和预测器，更新教师，保存实际状态。预测结果不会被当作事实写入。一次更新不通过已切断的上一轮反向传播，写入层依赖多轮训练。Memory 层此时保持不变。
- `--remember` 把本轮用户原话作为可查证记录。没有此开关仍会学习和更新状态，不收录原文。这里没有自动事实判定器。
- `recall` 只读，返回本人的出处或留空。分数是离线向量余弦。默认留空阈值 0.55 是试用值，不是校准的正确概率。并列最高也留空。加 `--trace` 才显示未采纳的候选及五张图。候选按插入顺序保存，时间和编号均不进入网络。这里对本人的小库精确扫描，还未处理大库性能。
- `teach` 需要明确指定一条本人记录，只更新 Memory 的全连接权重。一次校正只针对当时的预测图，不能保证后续不同说法或不同状态也正确。没有用它改动评估题。
- `open` 仅在当前个体目录核查原文。实验结果一律无执行权。

## 读代码的顺序

1. [model.py](model.py) 包含冻结三值接口、局部状态编码器、预测器、独立目标编码器、唯一的 Memory Decoder 和单轮学习。每个批次第 0 轴对应不同个体，6×6 在计算时展平为 36。
2. [material.py](material.py) 和 [train.py](train.py) 准备 32 个课程主题和原始个人训练。课程第三问的答复为目标选项的原句。层间没有对象名称或时间标签。已知出处只在训练损失中出现。
3. [mixed.py](mixed.py) 记录探索性补充。开发段比较 8、16、32 步后固定 8 步。混合组同时改变课程、步数、学习率与目标损失，跨组差异不能归为单个因素。
4. [assess.py](assess.py) 评估旧题和固定历史下的其他答复。每次只改变目标侧看到的答复。每个模型都有自己的教师，注意比较同一模型内部的复制基线。
5. [challenge.py](challenge.py) 对新题逐一交换两条经历的顺序。得分轴为个体与种子、顺序、话题、问题、候选。问题顺序是现在和最初。候选固定为甲和乙。
6. [diagnose.py](diagnose.py) 和 [traces.py](traces.py) 独立重算判定，导出对应第一位个体、种子 19 的 [24 题逐格回放数据](results/traces.json)。字符 p、m 和 0 对应 +1、−1 和 0。回放中 v 是对甲乙候选的余弦，m 依次是经历后状态、当前表征、预测图、记忆码。
7. [results/lock.json](results/lock.json) 在新题首次编码和评分前生成，锁定模型、脚本和题面。[results/postlock.json](results/postlock.json) 在评分后补记新编码和复核文件。开发过程和非独立部分见 [PLAN.md](PLAN.md)。
