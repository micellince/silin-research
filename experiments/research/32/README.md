# Silin 32 · 映射与决策的离线原型

> 以下完整复核命令使用[第 28–34 轮完整实验包](../../REPRODUCE.md)。仓库只保留部分中间数组。已解压完整包的读者可直接往下读。

[中文研究报告](../../../articles/28-35-prediction/32-mapping.md) · [方案](PLAN.md) · [新主题](holdout.json)

## 复现

在本目录使用 Python 3.12.13、NumPy 1.26.4、PyTorch 2.6.0，单线程 CPU。保留相邻的 28、30、31 目录结构。压缩包包含本轮需要的代码、旧权重和文本编码缓存。离线复核不需要模型服务。跨环境的浮点运算可能影响三值阈值和逐项相等检查。

```sh
python3 -B test_relay32.py
python3 -B verify32.py --refit
python3 -B analyze32.py --trace 1 --person 1
python3 -B analyze32.py --time
```

第一项包含八个隔离测试。第二项在临时目录重新训练 12 份批量读出模型并复核全部评分、快照与主题错配对照，保留原目录。去掉 --refit 可只重算判分。第三项读取原课程即时测试的 A、B、Q 和候选得分，主题取 1 到 32，个体取 1 到 10，按种子 19、71、233、509、997 各两人排列。最后一项测本机单人双候选耗时。

可选 `python3 -B verify32.py --encoder` 用本地 BGE 重新编码新题。需要用 SILIN_BGE 指向含 model.onnx 和 tokenizer.json 的目录。校验值见 ../28/lab.py，额外依赖见 ../28/requirements.txt。未附这两个模型文件。

## 最小接口

```python
from evaluate32 import read_head, OUT, np, t
with np.load(OUT/'trace.npz') as data:
    a = t.from_numpy(data['a']).float()
    keys = t.from_numpy(data['keys']).float()
model = read_head('birth','ternary')
result = model.choose(a,keys,feedback=False)
print(result['b'].shape, result['q'].shape, result['choice'][0,0])
```

输入 a 按个人、问题、81 格排列。keys 按个人、问题、候选、225 格排列。B 的 144 格按行展示，A、Q 用 ../31/growth.py 的 layout 还原增长时的空间顺序。choose 返回候选的零基下标，分差不超过 0.000001 时为 -1。它不检查来源可靠性或执行权限。示例把同一批已存快照重新喂给头部，未接入日常记忆。

## 证据

- relay32.py 定义两层及反馈，samples32.py 固定经历和候选，fit32.py 用两个等权损失训练。三值阈值 ±0.42，权重与局部运算为 FP32，反传沿用第 28 轮截断直通估计。连续对照只有 B 允许连续值。控制组 random 的映射始终固定，另含 11,664 个不可训练的随机权重。
- results/lock.json 在读取新题向量之前记录输入和训练产物的摘要。results/post.json 补充核验留出题向量、统计、测试脚本和诊断。仅在本轮实验目录写入。
- evaluate32.py 从第 80 轮末分别作答。scores.npz 中 birth_hold_0_ternary 表示原预训练、新主题、无闲聊、三值中继。各顺序题数组依次为 10 个体 × 2 个顺序 × 32 主题 × 2 问法 × 2 选项。题内候选位置固定，分差平局失败。legacy 只复算原始第 31 轮权重，旧库排名按原有的稳定排序规则处理并列。
- report.json 含全部起点、延迟、对照和翻转统计。trace.npz 保留原起点新题即时测试的所有层。crossed.json 是事后 31 种循环错配诊断。timing.json 记录首次实测时延，重跑只打印当前机器的结果。不要把单次二选一正确率或个体重复数当成独立主题数。
