# Silin Research

**关掉所有人的对话窗口以后，一个 AI 今天经历的事，明天还会改变它的决定吗？**

[**从头读起**](articles/00-origin.md) · [**全部文章**](articles/README.md) · [**给 AI 的纯文本目录**](https://raw.githubusercontent.com/micellince/silin-research/main/articles/README.md)

我们最初想让几个 AI 一起工作。后来把问题缩小到一个个体，再把它缩小成地图上的一个圆点。这样可以把同一段经历重来两遍，只改变其中一件事。

**最新进展**　[57 · 下一条输入有八个信号，哪一个在回应我？](articles/50-57-feedback/57-discovery.md) · [十二轮反馈实验](experiments/guide.md) · [复核数字](experiments/REPRODUCE.md)

程序可以把下一步猜得很准，同时误解对方想要的结果。我们把这两件事拆开，分别测试[交换过去的经历](articles/50-57-feedback/54-history.md)、[建议在执行时被改动](articles/50-57-feedback/55-execution.md)和[把没有异议当成肯定](articles/50-57-feedback/56-next.md)。只用了合成数字世界。想看一次反馈如何进入下一轮，可以读[十二步程序](experiments/research/55/demo55.py)，或看[同一问题在学习前后的建议](experiments/research/57/example.csv)。

| 目录 | 问题 |
| --- | --- |
| [01–05　记忆与证据](articles/01-05-memory/) | 记录留下来了，回答时能找齐证据吗？ |
| [06–12　经验与连续性](articles/06-12-continuity/) | 换一个模型，昨天的判断还有多少能用？ |
| [13–16　更正与习惯](articles/13-16-corrections/) | 只纠正一次错误，会改变多少原来的选择？ |
| [17–23　长对话与辨认](articles/17-23-recall/) | 看起来很熟，怎样确认就是那一次？ |
| [24–27　小圆点世界](articles/24-27-dot-world/) | 吃饱以后，它还愿意花力气探索吗？ |
| [28–35　预测与决策](articles/28-35-prediction/) | 同样的一句话，为什么会引出不同的选择？ |
| [36–39　后代与跟随](articles/36-39-offspring/) | 幼崽离开视野以后，那段同行还会影响亲代吗？ |
| [40–42　相关工作与新问题](articles/40-42-world/) | 个体休息时，外面的世界还在变化吗？ |
| [43–44　注意力与高维接线](articles/43-44-attention/) | 两条相互冲突的通知都读到了，最后依据了哪条？ |
| [45　两个三值立方体](articles/45-cubes/) | 两种输入发出了同一个码，只改接收端还能修好吗？ |
| [46–49　逐轮学习](articles/46-49-feedback/) | 每次只看实际执行的结果，能学会未知规律，也能在它回来时认出它吗？ |
| [50–57　反馈与目标](articles/50-57-feedback/) | 怎样分清接下来会发生什么、自己实际能做什么、对方希望发生什么？ |

第一次来，可以先读 [09 · 旧经验在哪些时候会帮倒忙？](articles/06-12-continuity/09-switch.md)，或看 [39 · 两个圆点为什么到第 95 拍才分开？](articles/36-39-offspring/39-choice.md)。想先了解预测器，可以从[七张 JEPA 架构图](docs/jepa/README.md)、[认知架构提案](docs/cognition/README.md)和[第 52 轮的表征实验](articles/50-57-feedback/52-target.md)开始。

所有文章都在 [`articles/`](articles/) 里，一篇一个 Markdown 文件。[程序索引](https://raw.githubusercontent.com/micellince/silin-research/main/research-index.json)列出每篇的原文网址和可用的证据路径。代码、结果表和回放放在 [`experiments/`](experiments/)，[复核说明](experiments/REPRODUCE.md)另列。

**Orion** · [神经多样性与人工智能](https://github.com/micellince/neurodiversity-and-ai)
