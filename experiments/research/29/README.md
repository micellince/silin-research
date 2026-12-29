# Silin 29 · 三值状态与网格尺寸

> 以下完整复核命令使用[第 28–34 轮完整实验包](../../REPRODUCE.md)。仓库只保留部分中间数组。已解压完整包的读者可直接往下读。

[研究记录](../../../articles/28-35-prediction/29-ternary.md) · [对照计划和异常处理](PLAN.md) · [对话与金标](../28/corpus.json) · [完整指标](results/report.json)

## 离线复查

从当前目录使用 Python 3.12、PyTorch 2.6.0、NumPy 1.26.4。保留相邻的 28 目录。下列命令重新计算 20 组的排名、状态和改口结果，核对训练前读出等价、训练后折叠、基线权重与得分一致性。只读已有结果，不会启动 Silin 或调用模型服务。

```sh
python3 -B verify.py
```

如需从冻结编码重训，在副本目录依次运行以下命令。使用了第 28 轮的工具代码、训练参数、合成语料、编码缓存及第 29 轮 probe_inputs.npz。不同平台的 SVD 和浮点运算可能在三值化时放大微小差异。严格复现检查在原机进行。

```sh
python3 -B train.py
python3 -B evaluate.py
python3 -B fold.py
python3 -B verify.py
```

- [model.py](model.py) 定义 6 种布局和 5 种历史更新方式。第 28 轮的 [network.py](../28/network.py) 提供两套头、训练过程和梯度代理。
- [evaluate.py](evaluate.py) 对每个问题从第 80 轮末分叉，另做清空干预及两种顺序的改口实验。原始探针在 [probes.py](../28/probes.py)。额外短句的冻结编码仅服务于探针，和训练语料相互独立。若删除该缓存，重新编码需要上一轮同款本地 BGE 和对应依赖。
- [fold.py](fold.py) 在训练后把均值折入线性层，检查逐条输出。折叠仍约束四行权重相同。独立训练的 direct 允许四行分化。
- [fit.json](results/fit.json) 含参数数目、首末损失、环境和输入哈希。[scores.npz](results/scores.npz) 每种配置一个 10×20×42 数组，依次对应种子与个体、测试问题、候选。[reversals.json](results/reversals.json) 是改口对照的两条分支对新旧答案的打分差。完整结果含所有种子，不能把同一问题换随机种子当成独立用户。
