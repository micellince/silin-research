# Silin 55 · 分开建议、实发和后果

**Orion** · [文章](../../../articles/50-57-feedback/55-execution.md) · [原设计](PLAN.md) · [全映射补测](MAPS.md) · [统计汇总](results/summary.json)

最快的入口是 `python3.12 -B demo55.py`，在本地走 12 步，模拟一次中断，不用启动服务或加载权重。列出作答位置、目标、建议、实际发出、两次预测、收到的回应以及下一个输入在原位置的第一个读数。0、1、2 是三个符号的数组下标。

- [cycle55.py](cycle55.py) 的 Loop 复用 [54](../54/README.md) 的预测器和连接器。predict、execute、observe 对应建议、实际动作和新输入。只容许一个未结事件。observe 的反馈参数缺失时仍学新图，跳过个人数字的更新。
- [snapshot55.py](snapshot55.py) 只保存实验学习器，包含模型、优化器、慢速副本和待结事项，未保存环境、未来流或主机状态。恢复时不重复执行。就绪样例 27,740 字节，仅说明这一版的序列化大小。
- [run55.py](run55.py) 的 [主批](results/run/) 每个初值先走 1,024 步，再在四种环境四种算法下分开走 2,048 步。共 32 个初值。hit_prior、hit_sent、goal 逐步各记一次。edges 按原计划为行、实际动作为列。自然对数损失先乘一百万逐步取整。
- [maps55.py](maps55.py) 的[第二批](results/maps/)每个初值先走 1,024 步，再试 28 种环境、四种算法，各 128 步。共 24 个初值。grid 每步最多三次，chosen 只看选中的建议。exposed 累计走完三种建议后的步数，包含首次走完当步。随机版本没有 grid 分数。
- [时序与恢复](test55.py) · [全部映射与条件预测](test_maps55.py) · [主批复核](audit55.py) · [补测复核](audit_maps55.py)。

## 复核和重跑

请从本目录运行，保留相邻实验文件夹和上级的两个 feedback 公共脚本。复核计数只需 Python 标准库。完整重跑使用 Python 3.12、NumPy 1.26.4。

```sh
python3 -B audit55.py
```

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python3.12 -B test55.py
python3.12 -B test_maps55.py
python3.12 -B run55.py --out "$work"
python3.12 -B maps55.py --out "$work"
python3.12 -B audit55.py --dir "$work" --write
diff -qr results "$work"
```
