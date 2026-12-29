# Silin 53 · 两份预测与外部连接器

**Orion** · [文章](../../../articles/50-57-feedback/53-routing.md) · [原设计](PLAN.md) · [独立行动](ACTIVE.md) · [统计汇总](results/summary.json)

[world53.py](world53.py) 创建两份独立状态。[connect53.py](connect53.py) 沿用 [52](../52/README.md) 的训练，先由初始图的共现关系产生通道掩码。只有当额外回应到达才更新其来源。

[run53.py](run53.py) 的[第一批](results/split/)有 24 个初值，各 4,096 步，分组模型决定实际执行。其他方法对同一条经历给出预测。[active53.py](active53.py) 的[第二批](results/active/)更换初值，由六种方法分别主导 4,096 步。共 688,128 次实际执行。已知对应关系的版本仅供校验。

driver 负责选择，arm 是评分对象。hit 根据实际动作的预测与收到的额外数字比较。would 是未被改发时选择的动作按无噪声规则可能实现的结果，仅作诊断。goal 只给控制行动的版本记真实达成。late 汇总三个阶段各自末 512 步，first 仅两个换源点。alignment 是两组各两个模型分开对齐两张隐藏图后的八个计数。诊断分界为 80%，未把位置数当个体数。[测试](test53.py) · [按初值核算](audit53.py)。

## 复核和重跑

请从本目录运行，保留相邻实验文件夹和上级的两个 feedback 公共脚本。复核计数只需 Python 标准库。完整重跑使用 Python 3.12、NumPy 1.26.4。

```sh
python3 -B audit53.py
```

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python3.12 -B test53.py
python3.12 -B run53.py --out "$work"
python3.12 -B active53.py --out "$work/active"
python3.12 -B audit53.py --dir "$work" --write
diff -qr results "$work"
```
