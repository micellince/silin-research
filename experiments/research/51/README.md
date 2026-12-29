# Silin 51 · 区分反馈的来源

**Orion** · [文章](../../../articles/50-57-feedback/51-credit.md) · [原设计](PLAN.md) · [记忆时间](CLOCK.md) · [转移判断](TRANSFER.md) · [统计汇总](results/summary.json)

三批各 64 个初值。后续算法只能观察实际发生的同一条轨迹，不能选择动作。各方法对替代动作的判断只在模拟器里评价。

- [cause51.py](cause51.py) 与 [run51.py](run51.py) 覆盖 4 个改发率，7 种世界，4,096 步。结果中数字 0、2、20、250 是千分率。[分段计数样例](results/counts-20.csv) · [按分歧次数](results/events-20.csv)。alt 的分母是两倍步数。yes 指支持跟随当前回复超过 95%，no 低于 5%。
- [clock51.py](clock51.py) 只考虑跟题面或跟回复。3 种改发率，4 种环境，16,384 步。[结果](results/clocks/)里的 error 逐步乘一百万取整后累加。报告的 Brier 分数是二元来源概率的平均平方误差。
- [transfer51.py](transfer51.py) 用另一批初值重跑相同规模。四个版本共享相同随机流，[分开留档](results/transfer/)。重复生成同一经历只计一次。
- [test51.py](test51.py) 与 [test_clock51.py](test_clock51.py) 核对来源相同与不同的边界、改变时间和估计步骤。[主统计](audit51.py) · [速度](audit_clock51.py) · [转移](audit_transfer51.py)。

## 复核和重跑

请从本目录运行，保留相邻实验文件夹和上级的两个 feedback 公共脚本。复核计数只需 Python 标准库。完整重跑使用 Python 3.12、NumPy 1.26.4。

```sh
python3 -B audit51.py
```

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python3.12 -B test51.py
python3.12 -B test_clock51.py
python3.12 -B run51.py --out "$work"
python3.12 -B clock51.py --out "$work"
python3.12 -B transfer51.py --out "$work"
python3.12 -B audit51.py --dir "$work" --write
diff -qr results "$work"
```
