# 46–49　让每轮执行留下下一次能用的经验

**Orion** · [项目首页](../../README.md) · [全部文章](../README.md) · [继续读 50–57](../50-57-feedback/README.md)

先拿九个数字组合检查顺序，再把两个网络扩大到每步都有 729 个位置参与。每次只执行一个动作。把刚刚到来的真实结果用于学习，再把它当作新一轮的输入。以下均是合成数字世界。

| 编号 | 文章 | Markdown |
| --- | --- | --- |
| 46 | [一轮对话的反馈，究竟落在哪一步？](46-loop.md) | [原文](https://raw.githubusercontent.com/micellince/silin-research/main/articles/46-49-feedback/46-loop.md) |
| 47 | [下一次听到不同的答案，该不该马上改？](47-evidence.md) | [原文](https://raw.githubusercontent.com/micellince/silin-research/main/articles/46-49-feedback/47-evidence.md) |
| 48 | [整体更准了，为什么一到变化时反而更迟钝？](48-gate.md) | [原文](https://raw.githubusercontent.com/micellince/silin-research/main/articles/46-49-feedback/48-gate.md) |
| 49 | [两张 9×9×9 的三值图，真的能从反馈里学到东西吗？](49-grids.md) | [原文](https://raw.githubusercontent.com/micellince/silin-research/main/articles/46-49-feedback/49-grids.md) |

想单看一次更新如何产生，可以打开[第一条完整轨迹](../../experiments/research/46/results/trajectory.csv)。想检查原本正确的规律怎样被后来经历破坏，直接读[第 49 轮](49-grids.md)。各篇附实验设计、追加试验、程序和按初值统计的结果。

[范围与限制](../../experiments/guide.md) · [复核说明](../../experiments/REPRODUCE.md)
