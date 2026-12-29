# Silin 50 · 证据的重复和共同原因

**Orion** · [文章](../../../articles/50-57-feedback/50-evidence.md) · [原设计](PLAN.md) · [追加方案](CALIBRATE.md) · [统计汇总](results/summary.json)

前两份网络从 [49](../49/README.md) 的相同初值独立学习各自世界，后续静止。每个参数设置都在同一条经历上评估，只有开放九个不同位置、按来源去重的版本控制行动。计分不能把其他版本的猜测算成它们也完成了那些动作。

- [evidence50.py](evidence50.py) 与 [run50.py](run50.py) 实现两份预测、证据更新和 24 段实际轨迹。首批 5001–5032。[独立噪声](results/independent/)和[共同干扰](results/coherent/)各 197,271 步。
- [calibrate50.py](calibrate50.py) 使用 5033–5064。[估计干扰率](results/uncertain/)保留热身后的结果。[成对世界](results/fork/)检验分开前后能不能判断临时变化。
- [test50.py](test50.py) 核查后验和成对世界。[audit50.py](audit50.py) 与 [audit_extra50.py](audit_extra50.py) 复核轨迹、窗口和统计。

wrong 是选择长期规律的错误率，不能按每格预测的错误率理解。after 和 after_wrong 是合格的孤立干扰之后的次数与错误次数。汇总的 after_switch 仅看第二段起，rest 是各段第 17 步起。共同发生的事件使多个来源相关，不能把每格当独立试验。

## 复核和重跑

请从本目录运行，保留相邻实验文件夹和上级的两个 feedback 公共脚本。复核计数只需 Python 标准库。完整重跑使用 Python 3.12、NumPy 1.26.4。

```sh
python3 -B audit50.py
```

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python3.12 -B test50.py
python3.12 -B run50.py --out "$work"
python3.12 -B calibrate50.py --out "$work"
python3.12 -B audit50.py --dir "$work" --write
diff -qr results "$work"
```
