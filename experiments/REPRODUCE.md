# 实验复核说明

[全部文章](../articles/README.md) · [实验对照](guide.md) · [项目首页](../README.md)

阅读正文、查看数据和核对下列统计都可以直接用仓库中的文件。需要在本地运行时，用 Git 获取源码，在仓库根目录执行命令。

```sh
git clone --depth 1 https://github.com/micellince/silin-research.git
cd silin-research
```

## 先花几秒核对一个结论

在源码根目录运行下面的命令。只需 Python 3.9 或更新版本的标准库，不下载文件。

```sh
python3 tools/check_results.py
```

它从第 37、39 轮逐图记录和第 44、45 轮逐组记录重新计数，也核对第 35、38 轮摘要。它不会重新训练，也不会重做第 39 轮的权重互换。要检查互换，请读 [repeat.js](research/39/repeat.js) 并执行下面的 `full` 路径。请保留 Python 的断言检查。

## 两个立方体能否连续算对 72 步？

用标准库核对单格上限、逐模型记录、发码互换与 72 步周期。在根目录运行 `python3 -B experiments/research/45/audit45.py`。完整重训、从空目录生成结果以及逐字节对照的方法见[第 45 轮说明](research/45/README.md)。数据全部由程序生成。

## 换接线和换通知，结果各变了多少？

第 44 轮的四份方案、合成文本、冻结编码、程序、逐组记录和汇总都在仓库里。按[第 44 轮说明](research/44/README.md)可以先用标准库复算，再从同一段经历重跑所有接线和三次补测。下方的早期归档不参与本轮。新版[认知架构图](../docs/cognition/README.md)仍是提案。

## 试试同一个问题怎样引出不同的选择

复核时使用 CPU、Python 3.12.13、NumPy 1.26.4、PyTorch 2.6.0，限制为单线程。下列命令在源码根目录执行。已有这些依赖时可断网运行，不需要模型服务、账号或私人材料。不要用 `-O` 跳过断言。

```sh
cd experiments/research/35
python3.12 -B quick35.py
python3.12 -B quick35.py --scene 3
python3.12 -B quick35.py --scene 9
```

第一道题特意挑了能成功的例子，第二道用来看失败，第三道把时间条件藏在场景中。它们只演示一个初值和一个版本。[最小示例说明](research/35/QUICK.md) · [完整对照](../articles/28-35-prediction/35-sleep.md)

仓库提供样例所用合成语句的冻结编码，没有附第三方语言模型权重。若要换自己的句子，另按[第 28 轮编码说明](research/28/README.md)准备相同的文本编码器。即使输入完全一致，换平台、线性代数库或并行设置也可能让阈值附近的格子翻转。

## 可选的批量训练产物

第 28–35 轮的部分完整训练需要早期归档中的大数组。下列附件固定在 [research-42](https://github.com/micellince/silin-research/releases/tag/research-42)，其中沿用归档时的目录名称。

| 目的 | 数据 | 运行目录 |
| --- | --- | --- |
| 重算第 28–34 轮 | [完整实验包 28–34](https://github.com/micellince/silin-research/releases/download/research-42/Silin-28-34.zip) | 解压，保留相邻目录，如 `Silin-28-34/research/34` |
| 重算第 35 轮 | [完整实验包 35](https://github.com/micellince/silin-research/releases/download/research-42/Silin-35.zip) | 解压，进入 `Silin-35/research/35`。它已包含依赖的早期输入，无需先下载上一包 |

源码中保留合成语料、实验方案、程序、评估表、示例和精选数组。批量训练产物单独放在两个完整包里。下载后先核对[压缩包 SHA-256](https://github.com/micellince/silin-research/releases/download/research-42/SHA256SUMS)。两个实验包内另有 `FILES.sha256`，可在解压后的包根目录运行 `shasum -a 256 -c FILES.sha256`。会覆盖结果的命令应在工作副本里运行。

### 逐轮重算

在对应包的 `research/编号` 目录内运行。表里的 `python` 指上面的 Python 3.12 环境。每轮目录的 README 给出了完整训练条件和其他对照。使用冻结编码的复核不包括重新下载、生成文本编码的过程。

| 轮次 | 命令 | 能核对什么 |
| --- | --- | --- |
| [28](research/28/README.md) | `python -B verify.py --full`，再执行 `python -B viewer.py` | 重训 F 的五对网络，核对权重，重建 100 轮观察页 |
| [29](research/29/README.md) | 依次用 `python -B` 执行 `train.py`、`evaluate.py`、`fold.py`、`verify.py` | 核对三值更新、排序和折叠对照。只执行最后一步可以查现成结果 |
| [30](research/30/README.md) | `python -B verify.py` 和 `python -B reproduce.py` | 从缓存重训，核对目标分支和留出题结果 |
| [31](research/31/README.md) | `python -B verify31.py --refit` | 扩容前的共同状态、分叉、训练及测试输出 |
| [32](research/32/README.md) | `python -B test_relay32.py` 和 `python -B verify32.py --refit` | 两级映射与反馈对照 |
| [33](research/33/README.md) | `python -B audit33.py` 和 `python -B verify33.py --refit` | 七种尺寸，70 个数组 |
| [34](research/34/README.md) | `python -B audit34.py` 和 `python -B verify34.py --refit` | 语句顺序、配对与跨初值条件，108 个数组 |
| [35](research/35/README.md) | `python -B verify35.py`，需要重训时加 `--refit` | 原计划指纹、独立复算和分组重训。先用原包验证，后续重试请重新解压 |

## 小圆点世界

在源码根目录运行 `node experiments/verify.cjs --full`，可在临时目录重跑第 24–27 轮并比对归档。第 36–39 轮在各自目录按说明依次运行。复核环境为 Node.js 26.15.0，统计脚本用 Python 3.9.6，第 39 轮另用 NumPy 2.0.2。这组实验无需 PyTorch。

- [36 代际交接](research/36/README.md)含 512 个家系和多组干预。保留子目录里的基线文件。
- [37 跟随多久](research/37/README.md)比较同一地图的不同独立规则，需保留相邻第 36 轮目录做核对。
- [38 观察与位移](research/38/README.md)分开记录观察者视野与圆点视野。
- [39 首次改道](research/39/README.md)在 `experiments/research/39` 运行 `JOBS=3 sh run.sh check`，使用已存记录复算统计和回放。改成 `JOBS=3 sh run.sh full` 会重跑三批模拟，并在独立复核中重新做互换。全量计算需要更长时间。

第 01–23 篇为[早期选编](../history/README.md)，其中[第 22 轮](research/22/README.md)另有可重跑的实验。第 40、41 篇为调研，来源表附证据位置和引用边界。第 42 篇是待验证的设计。要重新生成七张 JEPA 图与图解，在仓库根目录运行 `python3 tools/build.py`。
