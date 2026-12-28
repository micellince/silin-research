# Silin Research

**如果观察和行动都一样，只改变困意，小圆点眼里的危险会变吗？**

它只剩 19.44 点体力。一颗紫球就在面前，碰到有 70% 的机会加 50 点，30% 的机会扣 26 点。只要输掉这一次，它就会耗尽体力。我们把睡眠压力从 30 调到 90。危险没有变，网络给出的耗尽概率却从 **6.24%** 升到了 **10.06%**。两次都离 30% 很远。[查看试算数据](experiments/research/27/results/checkpoints.json)

我们希望一个个体能根据自身状态改变选择，同时仍能判断，哪些外部事实没有因此改变。这个小实验把问题分开了。它认为下一步会怎样？它有多少把握？它愿意怎么做？

## 从架构图读起

[**JEPA 架构图解 · 从一次预测到一次选择**](docs/jepa/README.md)　·　[下载单文件离线版](https://raw.githubusercontent.com/micellince/silin-research/main/docs/jepa/index.html)　·　[第 27 轮研究记录](experiments/RESEARCH-27.md)

[![LeCun 2022 年提出的六模块智能体及其环境反馈。进入图解查看每个模块的信号。](docs/jepa/01-agent.svg)](docs/jepa/README.md)

| 想看什么 | 直接打开矢量图 |
| --- | --- |
| 完整智能体与世界模型 | [01 感知到执行](docs/jepa/01-agent.svg) · [02 JEPA 两条编码路径](docs/jepa/02-jepa.svg) · [03 H-JEPA 分层规划](docs/jepa/03-hierarchy.svg) |
| 从图像和视频里学习，再驱动机械臂 | [04 遮挡预测](docs/jepa/04-masking.svg) · [05 动作与身体状态进入网络](docs/jepa/05-action.svg) · [06 选动作和重规划](docs/jepa/06-planning.svg) |
| Silin 的证据与待验证方案 | [07 小圆点的监督基线与下一项假说](docs/jepa/07-dot.svg) |

图 1–3 根据 [LeCun 的架构构想](https://openreview.net/forum?id=BZ5a1r-kVsf)重新绘制，图 4–6 核对了 Meta 的论文和代码，逐项出处见[图解](docs/jepa/README.md)。第 27 轮用五个读数监督一个小网络。图 7 中让网络学习未来表征的配对实验仍待进行。

## 研究档案

Silin 研究一个问题。即使换了会话、模型或运行设备，一段亲历怎样继续影响这个个体对下一件事的判断？这里记录对记忆、个体差异和预测的探索，保留没有改善的对照和仍会失败的情境。

- [01–23　研究地图](history/README.md)收录按轮次整理的方法、结果、限制、原始数据集出处与五份汇总统计。早期轮次仅提供选编，部分是研究计划。
- [22　多种未来](experiments/research/22/README.md)单独保留了一项可重跑的表征预测实验。冻结编码器和 GRU 后，只改判断预测偏差的方式，检查中间地带的异常。
- [24–27　小圆点实验室](experiments/README.md)收录四轮报告、实验计划、模拟器、训练代码、权重、原始数表和四个离线回放。每轮物理规则与评估口径见对应报告。
- [神经多样性与人工智能](https://github.com/micellince/neurodiversity-and-ai)单独整理跨学科讨论。小圆点世界的结果只适用于列出的模拟条件。

## 复现与阅读

下载 [main 分支压缩包](https://github.com/micellince/silin-research/archive/refs/heads/main.zip)，解压后直接打开 `docs/jepa/index.html`。想亲手调一次体力和睡眠压力，打开 `experiments/research/27/Dot-World-27.html`。图解和回放均可离线阅读，查看论文与上游源码需要联网。

在仓库根目录运行以下命令。第 22 轮的 Python 依赖见其复现说明。小圆点实验用 Node.js 26.15.0 核验，图解用 Python 3.9 及以上构建，均使用标准库。

```sh
node experiments/verify.cjs          # 检查已有结果并重建回放
node experiments/verify.cjs --full   # 临时目录内重跑 24–27，核对数据和回放
python3 tools/build.py               # 从图形源码和 Markdown 重建七张图与离线图解
```

**Orion** · 研究记录与可复现实验。仅包含公开可分享的研究材料，个人对话、运行数据库与设备配置均未收录。
