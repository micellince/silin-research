# Silin 52 · 学习下一张图的内部表征

**Orion** · [文章](../../../articles/50-57-feedback/52-target.md) · [原设计](PLAN.md) · [不均衡补测](SKEW.md) · [统计汇总](results/summary.json)

两批各 24 个新初值 × 4 类环境 × 2,048 次真实转移。相同经历下并行测试不同的训练目标。主动执行由外部输入流提供。没有向模拟器逐项请求替代回复的答案。

- [latent52.py](latent52.py) 沿用 [49](../49/README.md) 的 9³ 邻域、优化器和三值。每格十二路独热编码共 36 项，输入权重 36×3，动作转移 3×3×3。慢速副本与独立读出不算在这 135 个可训练参数里。
- [run52.py](run52.py) 初值 5201–5224，分别给 [1](results/1/)、[3](results/3/)、[6](results/6/)、[0](results/0/) 路有效观测。hit 分母为步数乘 729。next_single 统计整张预测图只发一种码的帧数，分母是步数。读出始终在更新之前计分。
- [skew52.py](skew52.py) 用 5225–5248 处理[类别偏斜](results/skew/)。n_major、n_minor 依照未来隐藏数划分，只作分析。hit_major、hit_minor 仍然针对带噪的可见输入。两批的 loss 均先逐步对位置平均，乘一百万取整，再分段求和。各版本目标不同，损失不能直接用来排高低。
- [梯度与顺序](test52.py) · [不均衡与对照](test_skew52.py) · [复核主批](audit52.py) · [复核补测](audit_skew52.py)。

## 复核和重跑

请从本目录运行，保留相邻实验文件夹和上级的两个 feedback 公共脚本。复核计数只需 Python 标准库。完整重跑使用 Python 3.12、NumPy 1.26.4，梯度核对另用 PyTorch 2.6.0。

```sh
python3 -B audit52.py
```

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python3.12 -B test52.py
python3.12 -B test_skew52.py
python3.12 -B run52.py --out "$work"
python3.12 -B skew52.py --out "$work/skew"
python3.12 -B audit52.py --dir "$work" --write
diff -qr results "$work"
```
