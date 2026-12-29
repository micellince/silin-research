# 50–57　预测下一次输入，能否学会配合对方？

**Orion** · [项目首页](../../README.md) · [全部文章](../README.md) · [从第 46 轮读起](../46-49-feedback/46-loop.md)

这一组围绕一个很小的循环。先从现在能看到的情况预测，选一个建议，记录实际发出的动作。下一条输入到了，既是上次执行的后续，也是这次要处理的新情况。程序究竟该从这里学什么？

想看反馈如何进入下一轮，建议从 [55 的执行偏差](55-execution.md)读到 [56 的无关反馈](56-next.md)和 [57 的匿名线索](57-discovery.md)。想看预测网络本身，从 [52](52-target.md) 开始。

| 编号 | 文章 | Markdown |
| --- | --- | --- |
| 50 | [同一次执行带回 729 个数字，该相信多少？](50-evidence.md) | [原文](https://raw.githubusercontent.com/micellince/silin-research/main/articles/50-57-feedback/50-evidence.md) |
| 51 | [下一句跟刚才的回答有关吗？](51-credit.md) | [原文](https://raw.githubusercontent.com/micellince/silin-research/main/articles/50-57-feedback/51-credit.md) |
| 52 | [把真正到来的下一帧，交给另一个编码器](52-target.md) | [原文](https://raw.githubusercontent.com/micellince/silin-research/main/articles/50-57-feedback/52-target.md) |
| 53 | [两件事都能预测，哪件事跟这次回答有关？](53-routing.md) | [原文](https://raw.githubusercontent.com/micellince/silin-research/main/articles/50-57-feedback/53-routing.md) |
| 54 | [同一个现在，换一份过去，会怎样？](54-history.md) | [原文](https://raw.githubusercontent.com/micellince/silin-research/main/articles/50-57-feedback/54-history.md) |
| 55 | [八成的后果都猜对了，为什么只做成一成？](55-execution.md) | [原文](https://raw.githubusercontent.com/micellince/silin-research/main/articles/50-57-feedback/55-execution.md) |
| 56 | [只有下一次输入，能学会对方想要什么吗？](56-next.md) | [原文](https://raw.githubusercontent.com/micellince/silin-research/main/articles/50-57-feedback/56-next.md) |
| 57 | [下一条输入有八个信号，哪一个在回应我？](57-discovery.md) | [原文](https://raw.githubusercontent.com/micellince/silin-research/main/articles/50-57-feedback/57-discovery.md) |

## 从这几轮留下的结构

| 时刻 | 这时知道了什么 | 程序做什么 |
|---|---|---|
| 收到当前输入 | 眼前的快照和以往的经历 | 编码，给每个可选动作预测一张未来图。连接器和读出器据此提出建议 |
| 发出回答 | 最后做出的动作 | 记录这条建议如何落实，取出实发动作的事前预测 |
| 收到下一条输入 | 新的可见结果 | 先核对预测。用新图的表征训练预测网络，另看新证据能否区分不同的意图 |
| 下一轮开始 | 刚刚用于学习的输入也是新问题 | 用更新后的参数做新的预测 |

这是几份程序合起来支持的设计线索。第 55 轮实现了建议、实发和接收的顺序与中途恢复。第 56 轮撤掉单独的回应栏，用数字测试不同判断怎样接受新证据。第 57 轮让接收程序自己选择线索，并在目标改动时检查它能否更新判断。全部程序都没有接入语言模型。没有为 User、Self、World 指定三条坐标，也没有测量人的心理或真实用户意图。

[数字与配对差值](../../experiments/research/feedback-effects.json) · [怎样验证](../../experiments/REPRODUCE.md) · [一份十二步程序](../../experiments/research/55/demo55.py)
