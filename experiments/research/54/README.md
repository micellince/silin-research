# Silin 54 · 现在相同，过去不同

**Orion** · [文章](../../../articles/50-57-feedback/54-history.md) · [原设计](PLAN.md) · [反复恢复](RETURN.md) · [统计汇总](results/summary.json)

[memory54.py](memory54.py) 共用 [53](../53/README.md) 的预测网络，环境学习器和个人反馈权重分离。每条轨迹既能比较是否保存过去，还能检查遇到反例时能否改口。

- [run54.py](run54.py) 的 32 个初值 5401–5432，每条物理轨迹 5,184 步。两人和所有分支共用同一条物理轨迹。[probes](results/probes/) 是每个时点、每人 2,187 个未执行的比较。own 与 swap 参照无干扰旧关系，strength 是每人平均最大概率乘一百万。不能用这些值替代真实执行。
- [outcomes](results/outcomes/) 只按实际执行后收到的数评分。每个窗口记录条数、命中、高置信与自然对数损失之和，损失每步乘一百万取整。缺席没有个人观测，不能当成 4,096 个负例。
- [return54.py](return54.py) 用 5433–5464 生成[多次恢复](results/return/)。每个初值的 24 次间隔共用一条物理轨迹，四套来源与七种算法并行观察。按 episode 的 span 不重复计数。stay 恢复时偏向原解释，mix 依据已收到的数字更新五种保留比例。
- [测试主批](test54.py) · [测试恢复](test_return54.py) · [主统计](audit54.py) · [恢复统计](audit_return54.py)。

## 复核和重跑

请从本目录运行，保留相邻实验文件夹和上级的两个 feedback 公共脚本。复核计数只需 Python 标准库。完整重跑使用 Python 3.12、NumPy 1.26.4。

```sh
python3 -B audit54.py
```

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python3.12 -B test54.py
python3.12 -B test_return54.py
python3.12 -B run54.py --out "$work"
python3.12 -B return54.py --out "$work"
python3.12 -B audit54.py --dir "$work" --write
diff -qr results "$work"
```
