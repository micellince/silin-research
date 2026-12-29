# Silin 35 · 运行、结构与实验索引

> 第 35 轮的 `quick35.py` 可在仓库中直接运行。其余命令使用[第 35 轮完整实验包](../../REPRODUCE.md)。仓库只保留部分中间数组。已解压完整包的读者可直接往下读。

Orion · 2026-12-29

[本轮研究报告](../../../articles/28-35-prediction/35-sleep.md) · [小包的运行说明](QUICK.md) · [个体接口](session35.py) · [对照结果](EVIDENCE.md)

本目录有三类程序。只看样机，从 `quick35.py` 和 `session35.py` 进入。复核数字，从 `verify35.py` 进入。第一批尺寸实验的 `network35.py` 保留原来的结构供对照，后来的整合路径选用 `overlap35.make('rls_linear', seed)`。

## 运行

保留相对目录，在 `research/35` 执行。只看合成材料无需网络、API、模型权重或个人记录。这里用 CPython 3.12.13、PyTorch 2.6.0 和 NumPy 1.26.4，macOS arm64 CPU，计算进程各用一个线程。不要用 `-O` 关闭校验。跨平台的三值边界可能有浮点差异。

```sh
python3.12 -B quick35.py
python3.12 -B quick35.py --scene 3
python3.12 -B walk35.py --seed 71 --fold 0 --fact 0 --scene 9
python3.12 -B verify35.py
```

前两行在小包内也可以跑。第三行可换 5 个种子、3 折、两种事实配对和 16 道留出题。第四行会校验完整包文件摘要，从保存的输出复算指标，运行多个独立复核和 3,000 轮重启检查。需要重学主线时运行下面的命令，临时目录需留出约 2 GiB 余量。各阶段的计算文件在退出时清理。计时不要求逐次相同。

```sh
python3.12 -B verify35.py --refit
python3.12 -B stress35.py --turns 10000 --verify
```

`--refit` 在全部核验之外，重跑 [core、ports、late、more、focus 五组](replay35.py)。压缩数组按内容、形状和数据类型校验，JSON 按字节校验。完整包附有复核所需的主干输入和三条第一阶段原始轨迹。其余大数组按 [逐数组摘要](results/raw-arrays.json) 复建。独立分支的重训命令见下方子目录，主入口对它们主要复算冻结证据。不要把所有命令都理解为重训。

新句子需要同一套本地 [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 的 [ONNX 转换](https://huggingface.co/Xenova/bge-small-zh-v1.5)，以及 onnxruntime 1.32.0、tokenizers 0.21.4。将 `SILIN_BGE` 指向含 `model.onnx` 和 `tokenizer.json` 的目录。程序按[原指纹](../28/lab.py)核对，单句上限 192 个编码单元，不处理长文分段。可用 `python3.12 -B session_test35.py --with-encoder` 和 `python3.12 -B apispeed35.py` 复测。完整包不附中文模型，不会下载权重。

## 一轮怎样走

下面这段在两个包中都可用。问题和回答从冻结的小样本读取，测量代码知道行号，模型只得到编码。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from quick35 import read
from session35 import Session, BGE_ID

text, vectors, fixture = read()
encode = vectors.__getitem__
person = Session(encode, seed=71, encoder_id=BGE_ID)
for i, j in fixture["habit"][0]:
    turn = person.begin(text[i])          # 尚未看到答复，只读
    a, b, c = turn.signals
    error = person.finish(turn, text[j])  # 只有发生的答复能写入

local, contextual = person.sleep()
pool = [text[i] for i in fixture["catalog"]]
book = person.prepare(pool)
peek = person.begin(text[int(fixture["probe"][0])])
decision = person.recall(peek, book)
slot = int(decision.result.choice.item())
print(person.turn, local, contextual, None if slot < 0 else pool[slot])

with TemporaryDirectory() as directory:
    path = Path(directory) / "checkpoint"
    person.save(path)
    again = Session.load(path, encode, encoder_id=BGE_ID)
    assert again.turn == person.turn == 92
```

- 同一时刻可做任意多次 `begin`。提交成功只推进一轮，同时使所有旧预览失效。其他个体的预览不能拿来提交。整理也会使原预览失效。单进程单写者，无并发仲裁。
- 不查记忆可以只用 `begin` 和 `finish`。可选的 `prepare` 用固定接线建立候选码，本会话内可跨学习和整理复用，重启后要重建。也可直接传原文序列。记录由调用者提供，模型不保证它们都发生过。排序、拒答和执行权限分开。首名分数低于 0.32、领先不足 0.08 或没有候选时，`choice` 为 −1。不能拿这个值索引最后一项。
- `recall(..., contextual=True)` 才会试用前文修正。返回的 `contextual` 表示检测到线索并使用了这条路径，不能证明线索理解正确。两次整理之间继续写入实际问答，额外映射等到下次整理才重新估计。
- `save` 要求一个新目录。text/v2 存档包括个人张量、按序的输入与真实回复三值、整理边界、投影指纹和完成校验。恢复按原次序核对短期状态与交叉离差，再从上次整理时的前缀重建时序读出。每轮两份 int8 三值各 1,024 字节，磁盘有压缩。没有原文的向量仍可能关联个人。存档未加密，摘要用于发现不一致，不做身份认证。调用方负责记录适配器版本，自定义编码器务必使用自己的 `encoder_id`。

## 实际网络

| 部位 | 数值与更新 | 代码 |
|---|---|---|
| 输入 | 中文 512 维冻结向量减固定中心，归一化，用同一投影转为 1,024 格 −1、0、+1 | [输入](demo35.py) |
| 短时状态 m | 1,024 个浮点累积量，时间系数 0.20、0.50、0.80、0.94。每格从 12 个不重复、非自身的固定邻居收信号，阈值分布为 0.30 至 0.54 | [固定接线](network35.py) |
| 当前键 k | 前 768 格直接保留当前输入，其余 256 格乘上被置换的上次状态符号。计算前归一化 | [组合](route35.py) |
| B 与 A | k 乘个人预测权重 W 得连续预测，归一后阈值化得 256 格 B。B 经过固定映射扩到 1,024 格，和旧状态、当前输入、邻居信号合成 A | [预测](route35.py) |
| 学习 | 用实际回复的独立目标码 r 与连续预测做差。递推最小二乘按 P 调整新信息的写入，岭系数 3/17。实际 r 才能推进 m | [更新](overlap35.py) |
| C | 维护 k 和 r 的均值及交叉离差。新 k 减去个人均值，乘离差矩阵，再阈值化为 256 格。与 B 并行 | [个人状态](individual35.py) |
| Sleep | 第一奇异值至少为第二的两倍且两组各至少 4 条时，依据答复投影分组，分别计算 C。提问时只能用 k 选组。继续学习时固定分组轴，按实际答复更新对应组 | [分组](sleep35.py) · [持续学习](continuing35.py) · [长记录校验](longhistory35.py) |
| Memory | 预测阶段没有候选。读出时用从真实答复学习的 256×256 正定矩阵 D，按加权余弦与外部答复比较。可选时序修正仅改变本次查询 | [匹配](individual35.py) · [时序](temporal35.py) |

同样的初值可以学出不同的 W 和 C。P 跟输入历史有关，D 跟观察过的答复有关。D 的更新在数学上由答复集合与次数决定，不能把不同的问答对应归功给 D。所谓“自身的倾向”在本轮只指对既有问答关系的预测，未训练意愿、满意度、价值或真实动作结果。每个通道用多格信号表达一个状态，没有手工命名某格的语义。1,024 是本次选择的固定宽度，按经历增长的是记录和统计内容，未实现自动生长节点。

## 按问题寻找实验

| 问题 | 入口 |
|---|---|
| 下一快照中真正猜到了多少，何时应该少猜 | [扣除已知部分](FORECAST-PLAN.md) · [快照误差](results/forecast/scores.json) · [限制预测幅度](CONFIDENCE-PLAN.md) · [独立出题](novel/README.md) · [三套题结果](results/confidence/scores.json) |
| 把历史留得久，是否更会预测 | [独立重建和分组判据](forecast_check/README.md) · [按时间系数改变预测幅度](clock_gain/README.md) |
| 两个版本并存，还是后来替换了旧版 | [回到旧条件](REVISIT-PLAN.md) · [第三次观察](revisit35.py) · [读出结果](results/revisit/scores.json) |
| 谁提出什么，线索何时改变 | [线索试验](CUE-PLAN.md) · [独立的 120 句](wording/README.md) · [判别统计](results/cue/scores.json) |
| 改动历史能否定位，定位会不会骗过测评 | [主设计](PLAN.md) · [对调问题](challenge/README.md) · [静态计数](alternate/README.md) |
| 为什么改成两条输出，写入如何变化 | [读出设计](ROUTE-PLAN.md) · [递推最小二乘](online/README.md) · [留出集](results/held/transfer.json) |
| 追加记录、增长候选库和覆盖旧答 | [只推进状态](delay/README.md) · [扩库](long/README.md) · [更新与保留](retention/README.md) |
| 同题多答与语境距离 | [短语境](context/README.md) · [哪一轮有用](lag/README.md) · [独立复算](crosscheck/README.md) · [时序修正](TEMPORAL-PLAN.md) |
| 内容与倾向能否在同一个体共存 | [整合](INDIVIDUAL-PLAN.md) · [测量检查](contrast_audit/README.md) · [参照更新](REFERENCE-PLAN.md) · [全局偏移](DEVIATION-PLAN.md) |
| 整理、串扰、改学 | [主方向](RANK-PLAN.md) · [分组](SLEEP-PLAN.md) · [分组复核](sleep_audit/README.md) · [控制措辞](MATCHED-PLAN.md) · [连续学习](CONTINUATION-PLAN.md) · [加速遗忘](plastic/README.md) |
| 个体性来自什么，跨轮是否需要浮点 | [交换状态](transplant/README.md) · [半数主题打乱](null35/README.md) · [跨轮对照](STATE-PLAN.md) |
| 同一句里说了两件事 | [同字重排](polarity/README.md) · [规则](BINDING-PLAN.md) · [措辞检查](binding_audit/README.md) · [字频](binding_baseline/README.md) · [独立新题](role_holdout/README.md) · [复测](ROLE-PLAN.md) |
| 一个人身上同时有两种习惯 | [四个世界](TWO-PLAN.md) · [独立出题](reversibility_cues/README.md) · [分组诊断](SEPARATE-PLAN.md) |
| 保存和长期运行 | [文本循环测试](session_test35.py) · [长记录](stress35.py) · [完整文本路径计时](apispeed35.py) |

各子目录的计划按实际研究顺序保留。补充分支是在已经看到早期结果后设计的。摘要校验能防止误把后续代码当成原实验版本，无法证明所有分支在看到数据前已注册。没有从此系统向仓库外的服务投递数据。
