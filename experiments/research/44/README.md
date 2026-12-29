# Silin 44 · 接线维数与冲突的时间线索

**Orion · 2026-12-29 · 全部使用合成材料。** [中文结果](../../../articles/43-44-attention/44-wiring.md) · [第 43 篇提案](../../../articles/43-44-attention/43-architecture.md)

只改第 35 轮的一项稀疏连接。核心代码从 [35](../35/) 导入，直接读仓库里的 [example35.npz](../35/example35.npz) 和 [projection.pt](../30/results/projection.pt)。不下载模型，不读个人文件，不调用在线服务。测试只在内存中修改单个实验对象的接线，不能用原 35 的存档载入自定义图。

| 阶段 | 什么时候提出 | 输入与方法 | 逐条记录 | 汇总 |
| --- | --- | --- | --- | --- |
| [主试验](PLAN.md) | 看本轮结果以前 | [接线](wiring44.py) · [运行](run44.py) | [每个种子](results/circuits.csv) · [每组方向](results/decisions.csv) | [summary](results/summary.json) |
| [补测一](REVIEW-PLAN.md) | 看主试验以后 | [16 个主题](topics.tsv) · [96 句](notice-text.txt) · [运行](review44.py) | [方向](results/notices.csv) | [notice-summary](results/notice-summary.json) |
| [补测二](LENGTH-PLAN.md) | 看补测一以后 | [等长材料及短句对照](length-text.txt) · [运行](length44.py) | [方向](results/length.csv) | [length-summary](results/length-summary.json) |
| [补测三](PROBE-PLAN.md) | 看等长结果以后 | [读出两个位置与有效时间](probe44.py) | [留出题的四种排列](results/probe.csv) | [probe-summary](results/probe-summary.json) |

## 复算数字

在本目录运行。只需要标准库，不能用 -O。四个程序重新读取 CSV、按初值和题号配对、计数并与公开 JSON 比较。它们不会重新训练。信号摘要的相等可由 CSV 复核，逐格相等和邻边约束需要完整重跑。

```sh
python3 -B audit44.py
python3 -B notice_audit44.py
python3 -B length_audit44.py
python3 -B probe_audit44.py
```

## 从经历重跑

本轮在 macOS arm64 CPU 使用 Python 3.12.13、NumPy 1.26.4、PyTorch 2.6.0，单个计算线程。保留仓库相对目录。输入已缓存，安装过这些依赖后可断网运行。主试验的快速检查只跑初值 71，不写结果。下面使用临时目录，复现后与仓库逐文件比较。不同平台的浮点阈值附近可能产生差异。

```sh
python3 -B run44.py --smoke
out=$(mktemp -d)
python3 -B run44.py --out "$out"
python3 -B review44.py --out "$out"
python3 -B length44.py --out "$out"
python3 -B probe44.py --out "$out"
python3 -B audit44.py --dir "$out" --write
python3 -B notice_audit44.py --dir "$out" --write
python3 -B length_audit44.py --dir "$out" --write
python3 -B probe_audit44.py --dir "$out" --write
diff -qr results "$out"
```

两个补测提供 [96 行向量](notice-vectors.npy)和 [256 行向量](length-vectors.npy)。行号与相应 txt 一一对应，float32，每行 512 个值。后者 256 句中 192 句是长句，其余 64 句是短句。前者选错时间的短句和另一道题选对时间的短句相同，缓存按文本去重。两套材料彼此也可能有相同句子，不能把它们当作两个独立样本库。

如需重新检查编码，另备本地 [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 的 [ONNX 转换](https://huggingface.co/Xenova/bge-small-zh-v1.5)。环境变量 SILIN_BGE 指向包含 model.onnx、tokenizer.json 的目录，文件指纹见 [28/lab.py](../28/lab.py)。使用 onnxruntime 1.32.0、tokenizers 0.21.4。以下命令校对原文本和现有缓存，等长组逐题检查实际 token 数，不要求读者另备权重才能运行上面的试验。

```sh
python3 -B review44.py --encode
python3 -B length44.py --encode
```

## 怎样读一条记录

- seed 固定一套投影、初始化与接线，topic 从 1 算起。主试验的编号见 35 的 example35.npz 中的 themes，补测编号对应 topics.tsv。各组的四个符号依次为甲紧、甲宽、乙紧、乙宽。+ 表示更靠近自己试，- 表示更靠近先请教，0 表示差值未越过阈值。目标为 `+--+`。对含正负号的字段按文本读入。
- circuits.csv 的 reach_total 是 1,024 个点各自三跳可达数之和。active 是两位个体中实际开启局部读出的数量。A、B、C0、C1 是与同初值原图相比的格子差异数，c_shift 是本图 C 整理前后差异数。每种接线每个初值 64 次查询，A 每次 1,024 格，其他三项各 256 格。signals_sha256 是依次拼接四组 int8 信号的摘要。
- decisions.csv 的 pre、post 是同一份经历整理前后得到的方向。保持 A、B 不变是程序断言。关闭 mix 只把 [route35.py](../35/route35.py) 中系数为 0.14 的邻居项置零，历史键里仍有 256 个跨轮绑定位置。程序也没有改动全局随机输入投影或 1,024 × 256 的学习矩阵。
- notices.csv 的 new_first 和 new_last 保持新旧通知各自的内容并移动整条通知。把 new_first 的紧题与 new_last 的宽题比较，保持时间顺序并交换新旧标签，反向亦然。change_labels 是这种配对下的单项变化数。new_only 与 old_only 共用同一组已编码短句，反选时间是确定性的负对照。
- length.csv 中 first 和 last 指新通知的位置。conflict、agree、place 分别指相反期限、相同期限、只说地点。tagged 保留新通知标签，selected 只留下有效期限，两者都保留问题和问句。both_orders 只计在两种排列都四项全对的同一组。

- probe.csv 的四个符号换成同一主题的四种排列。依次为新在前且紧、新在前且宽、新在后且紧、新在后且宽。L 为新通知在前，T 为紧迫期限在前，direct 为直接预测有效期限紧，composed 为预测的 L、T 相乘。符号 + 表示是，- 表示否，0 为未定。前两列目标为 `++--` 与 `+--+`，后两列同为 `+-+-`。此处的四项全对和主试验的定义不同。shared 为两种接线共用的输入，0 表示该行无需区分个体或初值。

不能用这份材料定位 GPT 的注意力机制。它也没有训练第 43 篇的新架构。三项补测用显式模板处理有效期，不涉及隐含反讽、个人资料或人的行为测量。
