# Silin 48 · 用观测到的后果训练连接器

**Orion** · [文章](../../../articles/46-49-feedback/48-gate.md) · [方案](PLAN.md) · [拆分偏移的补测](SPLIT.md) · [结果汇总](results/summary.json)

在同一条 prior 轨迹上，固定长期和短期来源的预测，用不同的连接器重新学习。另让每个版本自己行动，结果分开存放。每批 48 个初值，各 6 个世界 × 6 种连接器 × 24,000 步。两批共 82,944,000 次自主执行。匹配经历的数量同样大，数据来自实际执行过的 prior，不能作为第二份独立样本。学习器、统计汇总和原始计数均不含语言或用户数据。

| 文件 | 说明 |
|---|---|
| [connect48.py](connect48.py) | 两种预测分布、9→12→1 连接器及更新。9 个输入含常数，输出有偏置，共 121 个参数 |
| [run48.py](run48.py) | 六组都有自己的两路估计，另把第 2 组的预测和经历原样分给各个重放连接器。每次记录预测后才收到实际执行的后果 |
| [split48.py](split48.py) | 新初值。保留三组，替换三组。检查偏移是否需要按证据强弱分别学习 |
| [第一批计数](results/) · [追加计数](results/split/) | 每个文件 48×24×6 行，每行是单个初值的一段。live 各自行动，matched 固定经历。六种环境与 [47](../47/README.md) 相同 |
| [test48.py](test48.py) · [audit48.py](audit48.py) | 小规模差分、时间顺序、旧算法对齐，以及标准库复核 |

第 3–24 段是汇总对象，头两段也完整保留。early 指前 64 步，rest 指剩余步数。grid 与 changed 的分母是步数乘九，分别统计命中和与 prior 的预测分歧。自主条件下这项分歧还包含轨迹差异。actual、goal 分母是步数，分别统计对实际结果的预见、执行目标的达成。重放没有 goal。每步的自然对数损失 loss 和短期权重 short 都先乘一百万四舍五入取整，再求和。还原平均值须除以总步数和一百万。汇总中 short 已转为百分比，loss 仍为每步平均损失，越小越好。配对各以一个初值为单位。汇总的全程平均按步数加权，配对差则平等对待每个初值。

在本目录运行。复核原始计数只需标准库，完整运行实测 Python 3.12 和 NumPy 1.26.4。保留上级的两个 feedback 公共脚本及相邻的 47 文件夹。

```sh
python3 -B audit48.py
```

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
python3.12 -B test48.py
python3.12 -B run48.py --out "$work"
python3.12 -B split48.py --out "$work"
python3.12 -B audit48.py --dir "$work" --write
diff -qr results "$work"
```

完整复跑两批在同机逐字节相同。若跨平台浮点算法造成路径分歧，保留新结果并比较每一段，尤其是实际行动和同轨重放的区别。不要用 -O 关闭断言。
