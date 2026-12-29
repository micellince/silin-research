# Silin 49 · 从整张反馈图学习

**Orion** · [文章](../../../articles/46-49-feedback/49-grids.md) · [原设计](PLAN.md) · [改版](ADAPT.md) · [噪声对照](RELIABILITY.md) · [统计汇总](results/summary.json)

三批各 24 个初值。第一批每步更新一次，先预测，再执行，后观察，反馈图就是下一轮输入。后两批查看哪些参数应该修复，三批初值互不相交。

| 程序 | 记录和分母 |
|---|---|
| [cubes49.py](cubes49.py) · [run49.py](run49.py) | 4 类环境 × 7 版本 × 6,000 步 × 24。每个版本独立行动，另用第一组的同一份经历重放。[邻域](results/field/) · [动作](results/code/) · [两者](results/both/) · [随机](results/independent/) |
| [adapt49.py](adapt49.py) | [6 类环境](results/adapt/) × 6 版本 × 6,000 步 × 24，另有同经历重放。稳定判据只读过去 48 步，最多存四份 |
| [trust49.py](trust49.py) | [每个初值](results/trust/) 先 1,024 步，8 类环境 × 5 版本 × 1,280 步。最后 256 步回到原规律。备选模型只旁观实际经历 |
| [test49.py](test49.py) · [check_adapt49.py](check_adapt49.py) · [test_trust49.py](test_trust49.py) | 核对梯度、没有未来信息、控制组和各轮触发条件 |
| [audit49.py](audit49.py) · [audit_adapt49.py](audit_adapt49.py) · [audit_trust49.py](audit_trust49.py) | 逐条核对窗口、位置、配对、恢复和接管次数 |

各百分数均从整数计数重建。actual、observed、obs 在三批汇总中依次表示同一项逐格观测命中，每步 729 格。point 只看指定格，goal 看是否真正实现所求，每步各一次。clean 和 aligned 用模拟器真值诊断。codes 是内码与隐藏类别的 3×3 计数，允许每个初值在每个评估窗口事后重命名一次。unique 只数该条 6,000 步经历里出现过一次的局部输入和实际动作组合。matched 不另计真实执行。完全随机的第三批里 clean 仅表示跟原公式有多相符。

## 复核和重跑

请从本目录运行，保留相邻实验文件夹和上级的两个 feedback 公共脚本。复核计数只需 Python 标准库。完整重跑使用 Python 3.12、NumPy 1.26.4，梯度核对另用 PyTorch 2.6.0。

```sh
python3 -B audit49.py
```

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python3.12 -B test49.py
python3.12 -B check_adapt49.py
python3.12 -B test_trust49.py
python3.12 -B run49.py --out "$work"
python3.12 -B adapt49.py --out "$work"
python3.12 -B trust49.py --out "$work"
python3.12 -B audit49.py --dir "$work" --write
diff -qr results "$work"
```
