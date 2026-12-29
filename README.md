# Silin Research

**关掉所有人的对话窗口以后，一个 AI 今天经历的事，明天还会改变它的决定吗？**

[**从项目起点读起**](history/from-sessions-to-worlds.md) · [**最近的实验与结果**](experiments/guide.md) · [**下载离线读本和实验包**](https://github.com/micellince/silin-research/releases/tag/research-42) · [复核指南](experiments/REPRODUCE.md)

我们最初想让几个 AI 一起工作。后来把问题缩小到一个个体，再把它缩小成地图上的一个圆点。这样可以让同一段经历重来两遍，只改变其中的一件事。

## 同一条路，走到第 95 拍才分开

在地图 44331 上，两个版本的亲代都花了体力，都有一只跟在身后的幼崽。左边在头 45 拍看得见它，右边一直看不见。接下来 49 拍，两边都收不到幼崽的信号，走的路仍然相同。

然后，剩余体力同为 81.54，眼前的食物也一样。**左边转向紫球，右边决定先睡六拍。** 两边最终分别在第 721 和 727 拍碰到紫球，都开出了 +50 的结果。

[![两条路线前 94 拍的信号和第 95 拍的评分差，甲转向紫球，乙先小睡](docs/route-44331.svg)](experiments/RESEARCH-39.md)

这张地图特意选来展示差异。这样的事有多常见？在另留的 32,768 张地图中，6,830 张出现了幼崽。只有 **123 对**在信号关掉以后才第一次改道，其中 **6 对**的第一次改选涉及紫球。把两边负责估计体力的 32 个连接权重互换，123 对在那个时刻的选择也全部对换。我们能指出这段经历通过哪里影响了这次决定，暂时说不清它有没有改变风险偏好。

[第 39 轮完整对照](experiments/RESEARCH-39.md) · [逐图记录](experiments/research/39/results/repeat.jsonl) · [下载双路回放](https://raw.githubusercontent.com/micellince/silin-research/main/experiments/research/39/Dot-World-39.html)

## 从哪个问题开始读？

| 问题 | 研究记录 |
| --- | --- |
| 为什么从多 Agent 工作台走到个体、记忆和世界？ | [项目的来路](history/from-sessions-to-worlds.md) |
| 昨天的经验什么时候反而会误导今天？ | [01–23　早期研究地图](history/README.md) · [22　多种可能的未来](experiments/research/22/README.md) |
| 体力、困意和风险怎么进入选择？ | [24–27　小圆点从觅食到预测](experiments/README.md) |
| 认出两个人，离学会根据经历选择还有多远？ | [28–35　网格、预测与读出](experiments/guide.md) · [一个能运行的样例](experiments/research/35/QUICK.md) |
| 只换出生种子、跟随时间或视野，后来会怎样？ | [36　代际](experiments/RESEARCH-36.md) · [37　跟随](experiments/RESEARCH-37.md) · [38　视野](experiments/RESEARCH-38.md) · [39　决策](experiments/RESEARCH-39.md) |
| 前人做过哪些相近的对照？ | [40　动物、机器人和人工生命](experiments/RESEARCH-40.md) · [41　接到大模型之外的预测器](experiments/RESEARCH-41.md) |
| 当个体暂停，世界还在变化，回来时它凭什么知道发生过什么？ | [42　世界与观察条件](experiments/RESEARCH-42.md) · 尚未运行的实验草案 |

## 从架构图读起

[**JEPA 架构图解 · 从一次预测到一次选择**](docs/jepa/README.md)　·　[下载单文件离线版](https://raw.githubusercontent.com/micellince/silin-research/main/docs/jepa/index.html)　·　[第 27 轮研究记录](experiments/RESEARCH-27.md)

[![LeCun 2022 年提出的六模块智能体及其环境反馈。进入图解查看每个模块的信号。](docs/jepa/01-agent.svg)](docs/jepa/README.md)

| 想看什么 | 直接打开矢量图 |
| --- | --- |
| 完整智能体与世界模型 | [01 感知到执行](docs/jepa/01-agent.svg) · [02 JEPA 两条编码路径](docs/jepa/02-jepa.svg) · [03 H-JEPA 分层规划](docs/jepa/03-hierarchy.svg) |
| 从图像和视频里学习，再驱动机械臂 | [04 遮挡预测](docs/jepa/04-masking.svg) · [05 动作与身体状态进入网络](docs/jepa/05-action.svg) · [06 选动作和重规划](docs/jepa/06-planning.svg) |
| Silin 的证据与待验证方案 | [07 小圆点的监督基线与下一项假说](docs/jepa/07-dot.svg) |

图 1–3 根据 [LeCun 的架构构想](https://openreview.net/forum?id=BZ5a1r-kVsf)重新绘制，图 4–6 核对了 Meta 的论文和代码，逐项出处见[图解](docs/jepa/README.md)。第 27 轮用五个读数监督一个小网络。图 7 中让网络学习未来表征的配对实验仍待进行。

## 阅读与复现

下载[离线读本](https://github.com/micellince/silin-research/releases/download/research-42/Silin-reader.zip)，解压后打开 `Silin-reader/index.html`。正文、架构图和回放均可离线阅读。查阅外部论文和在线源码需要联网。

要运行实验，可下载 [main 分支](https://github.com/micellince/silin-research/archive/refs/heads/main.zip)。第 28–35 轮的批量中间数组和完整复核环境说明见[实验包与复核指南](experiments/REPRODUCE.md)。通用语言模型服务不参与这些离线复核。

这里公开经过整理的研究记录、合成材料与模拟实验。最初几轮只有选编和部分汇总，文献调研、实验结果、待验证设想分别标注。另有[神经多样性与人工智能](https://github.com/micellince/neurodiversity-and-ai)收录跨学科讨论。

### 供程序读取

[research-index.json](research-index.json) 按 01–42 列出每篇的类型、题目和证据位置。早期选编指向研究地图中的条目，后续实验附方法、数据与回放路径。最后一篇标记为 `executed: false`。所有相对路径以本期源码根目录为准。

**Orion** · [研究起点](history/from-sessions-to-worlds.md) · [逐轮索引](experiments/guide.md)
