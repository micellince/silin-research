# Silin 46 · 执行以后才知道的事

**Orion** · [中文文章](../../../articles/46-49-feedback/46-loop.md) · [主方案](PLAN.md) · [追加检验](FOLLOWUP.md) · [汇总](results/summary.json)

一轮按这个顺序执行。提交九个预测 → 选择计划 → 确定实发 → 收到一个数 → 按所属条件更新 → 同一个数成为新输入。总计 10,000 次执行和 10,000 份到达的反馈，含第一次的输入和最后一次的后果。文件中的 step 从 1 起，内部数组下标从 0 起。

## 数据怎么看

| 文件 | 记录 |
|---|---|
| [live](results/live.csv) · [matched](results/matched.csv) | 32 个初值 × 8 组 × 3 段。前者各自行动，后者全部学 online 实际遇到的经历。重放只评分预测 |
| [curve](results/curve.csv) | 每段头 128 步按条件汇总。grid 每步分母 288，observed 与 achieved 各为 32 |
| [trajectory](results/trajectory.csv) · [rules](results/rules.csv) | 初值 4601 的 online 全轨迹与所有主实验规则。九位码按输入、实发从 N、Z、P 的顺序排，分别代表 −1、0、+1。举例，第二行第三列为收到 0、发出 +1 的情况 |
| [intervention](results/intervention.csv) · [shared](results/shared.csv) | 追加 32 个初值。前者实际行动，后者重放相同的 online 轨迹。fixed_own 与 hurt_others 是预测由错到对、由对到错的次数，一次更新可影响其余八格 |
| [novel](results/novel.csv) · [noise](results/noise.csv) | novel 中第三段共用 return 字段，实际目标为新规律 C。noise 是替换概率百分数。替换值有三分之一机会碰巧相同 |
| [history](results/history.csv) | A 或 C 历史，接相同 B 轨迹，再用两种测试交叉。first64 分母 576。每个初值内先把两种考题平衡后再比较 |

分段总量在 grid 或 total。以 turns×9 为分母。实际那一格的预测命中用 observed，目标达成用 achieved 或 goal，分母都是 turns。后缀 64、early 表示开头 64 步，后缀 256、tail 表示末 256 步。wait 是第一次连续 32 步全表正确之前已收到多少次新反馈，空值为未达到。中位数只对达到的个体计算。

[内层更新](core46.py)只收到实际可见的输入、两种回复和后果，不使用全表答案。[主实验统计](measure46.py)在模拟结束以后算成绩。[补测程序](variants46.py)的历史对照在实验端置换之前的动作列，学习器只能读到对应轨迹上的结果。选动作的目标独立给定，不训练如何形成目标。

## 复算和重跑

从本目录运行。数字复算只需 Python 标准库。完整重跑实测 Python 3.12、NumPy 1.26.4、PyTorch 2.6.0，CPU 单线程。沿用相邻的 [45/cubes.py](../45/cubes.py)。不要用 -O 关闭断言。

```sh
python3 -B audit46.py
```

```sh
set -e
work=$(mktemp -d)
python3.12 -B test46.py
python3.12 -B run46.py --out "$work"
python3.12 -B audit46.py --dir "$work" --write
diff -qr results "$work"
```

[test46.py](test46.py) 用 192 次完整立方体前向核对局部计算，还改变未来结果、替换计划并检查恢复状态。[audit46.py](audit46.py) 对已发布的整数、规则和一条完整轨迹做独立交叉检验。另一个空目录的完整重跑同机逐字节一致。不同浮点库可能产生差异。
