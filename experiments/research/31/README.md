# Silin 31 · 可增长的三值状态与 Memory Decoder

> 以下完整复核命令使用[第 28–34 轮完整实验包](../../REPRODUCE.md)。仓库只保留部分中间数组。已解压完整包的读者可直接往下读。

[研究报告](../../../articles/28-35-prediction/31-growth.md) · [预先记录的方案](PLAN.md) · [32 个新主题](new31.json)

## 离线复核

在本目录使用 Python 3.12.13、NumPy 1.26.4、PyTorch 2.6.0，单线程 CPU。压缩包保留了子目录 28、30 的必要代码、缓存与初始权重。常规复核不需要联网或取得模型服务。请使用同一环境，跨平台浮点差异可能影响三值阈值和逐位比较。

```sh
python3 -B verify31.py
python3 -B decisions31.py
python3 -B test_personal31.py
python3 -B verify31.py --refit
```

- 第一个命令检查输入和结果摘要、分叉、优化器、旧格、15 个最终模型和逐题评分。第二个命令只读这些分数，复算交换顺序后有几个问题翻转。平局算失败，任何一问平局的案例独列。
- 第三个命令在临时个人库测试增长、重启、去重、回滚、隔离和历史宽度。最后一个命令在空临时目录从第 30 轮权重重跑第 31 轮，逐项比较权重、状态和分数。不会重新训练公共文本编码器或第 30 轮课程。
- 可选 `python3 -B verify31.py --encoder` 需要本地 BGE 的 model.onnx、tokenizer.json，目录用 SILIN_BGE 设置。文件指纹见 ../28/lab.py，依赖版本见 ../28/requirements.txt。实验包未附这两个模型资源。新题使用 fresh.npz，旧题使用 ../28/results/encoded.npz。
- 不要在证据目录直接执行 experiment.py，它会写入 results。用 --refit 将新结果隔离。

## 实验约定

- growth.py 保留原有编号，分圈扩张。前 36 格复用第 30 轮的固定投影，其后追加固定随机投影。序列化顺序按编号，展示网格用 matrix()。Adam 旧坐标的动量和步数延续，新增坐标动量起始为零，共用该权重张量已有的步数。
- experiment.py 在第 16、32、48、60 轮依次用已见前缀训练 8、8、8、6 遍。每 6 轮截断反传。预测损失权重为 0.8。仅新到的经历按顺序推进持久状态一次。主实验到第 60 轮停止更新权重，没有第 64 轮扩容。18×18 由下面的个人库另验。
- 记录 `birth`、`mixed_birth`、`cold` 三种起点，每个起点包含 `decoder`、`joint`、`joint_raw`、`fixed9`、`fixed6`。前两组同源输入，第三组新增输入格可见完整文本向量的额外投影。最后两组分别停止在 9×9、6×6。种子为 19、71、233、509、997。参数量按个体计，未计教师和冻结文本编码器。
- trial.py 分别插入 0、1、4、8 轮闲聊。同一主题两次询问从相同状态独立读取。new_scores.npz 的每组数组按“种子及个体、两种经历顺序、主题、现在或最初、候选”排列。两候选余弦分差不超过 0.000001 视为平局。
- results/lock.json 固定代码、数据、分叉权重和模型。fit.json 记录每次迁移与训练。previous.json 含旧题、拒答和清空状态对照。new.json 是新题指标。readout.json 和 decisions.json 是事后诊断，不参与调参。post.json 单独校验附加代码、向量和结果。

## 独立的个人库原型

```sh
python3 -B personal31.py ./person-a init --mode decoder-only --course birth
python3 -B personal31.py ./person-b init --mode joint --course birth
python3 -B personal31.py ./person-a status
```

仅创建全新的实验目录。每人独立 SQLite。默认课程 mixed_birth，种子 19。处理新文字需要上述 BGE 资源。个人版 joint 采用 joint_raw 的输入方式，和主试验限制到 81 格的 joint 区分。个人版按单条在线更新，不等同于批量重放的成绩。

默认每 16 个有效样本长一次，边长上限 18。完成且去重的 `commit` 和确实改变读出的 `teach` 才计数。查询和重播不计。`commit 问题 回复 --remember` 额外保存问题原文和三值码。`recall 问题 --trace` 展示各张图和前三条，拒答门槛默认 0.55，尚未按个人数据校准。`open 编号` 读取原文。`teach 问题 编号` 教给对应来源。新列初始为零，仅做预测学习不会自动训练这些列。教旧记录时只监督其原始宽度。

本轮没有写入任何在用的个人库，没有修改 Guard，也没有接入 Harness。
