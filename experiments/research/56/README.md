# Silin 56 · 从下一次输入学习

**Orion** · [文章](../../../articles/50-57-feedback/56-next.md) · [原设计](PLAN.md) · [稀疏线索](CLUE.md) · [没有异议](SILENCE.md) · [异议统计](results/silence/summary.json) · [统计汇总](results/summary.json)

真实输入接口只给 729×12 的数和位置。两张 9³ 预测图沿用 [54](../54/README.md)。模型可以看实际发出的回复。模拟器内部在每次执行后才算目标是否达到。所有位置编号与动作均为合成数字，没有自然语言。

| 试验 | 对应文件和统计单位 |
|---|---|
| [主批](results/walk/) | [预测与连接器](implicit56.py) · [环境与执行](run56.py)。32 个初值，512 步后复制给 4 类可见环境、5 组策略，各 2,048 步。decoy 复用 same 的全部轨迹，目标不同，只另评分。fresh 是过去从未提问的位置，novel 是其中达成的次数。loss、plus、none 分别是方向对数损失、正向假设份额和无关假设份额，各步乘一百万取整再累加 |
| [少量明确线索](results/clues/) | [clue56.py](clue56.py)。另 24 个初值，512 步后 2 档概率 × 2 类接收者 × 4 组，每条 2,048 步。prior 表示本轮行动**之前**已经收到的线索数所在区间的下限。n 是该窗口落在这一档的步数，before 是这行开始时的实际累计。share 仅在 mix 中统计，代表方向的权重，逐步乘一百万取整 |
| [只有异议](results/silence/) | [silence56.py](silence56.py)。另 32 个初值，512 步后 3 类接收者 × 4 组，各 2,048 步。events 是异议次数，false_alarm 是其中实际达标的次数，missed 是没有异议但未达标的次数。forecast 是按改发概率加权的事前达成估计，square 是它对真实达成的平方误差，mass 是最大单个候选的概率。三项逐步乘一百万取整 |

三批都先预测后执行，收到新图学习一次。第一批的未知方向、第二批的距离含义、第三批的异议概率假设均见各自的设计。这些都是人工构造的条件，并没有任何类别可直接对应某一句话。已选择动作会改变数据分布，不能把主动轨迹当成完全相同的样本。

[主批测试](test56.py) · [稀疏测试](test_clue56.py) · [异议测试](test_silence56.py) · [主批复核](audit56.py) · [线索复核](audit_clue56.py) · [异议复核](audit_silence56.py)

## 复核和重跑

请从本目录运行，保留相邻实验文件夹和上级的两个 feedback 公共脚本。复核计数只需 Python 标准库。完整重跑使用 Python 3.12、NumPy 1.26.4。

```sh
python3 -B audit56.py
python3 -B audit_silence56.py
```

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python3.12 -B test56.py
python3.12 -B test_clue56.py
python3.12 -B test_silence56.py
python3.12 -B run56.py --out "$work"
python3.12 -B clue56.py --out "$work"
python3.12 -B silence56.py --out "$work"
python3.12 -B audit56.py --dir "$work" --write
python3.12 -B audit_silence56.py --dir "$work" --write
diff -qr results "$work"
```
