# Silin 的一次判断与一次学习

**Orion · 第 43 篇架构提案**　[设计说明](../../articles/43-44-attention/43-architecture.md) · [第 44 轮实验](../../articles/43-44-attention/44-wiring.md) · [早期 JEPA 图解](../jepa/README.md)

从左上方读起。后文可以改变当前判断。右边的学习路径要等结果真实发生，不能让左边提前看到答案。

[查看矢量原图](architecture.svg) · [交互版 HTML](index.html)

GitHub 会显示 HTML 源码。把 `index.html` 单独保存到本机，用浏览器打开就能操作，无需安装依赖。先换两条通知的顺序，再只换新旧标签。图下方的计数取自[等长输入补测](../../experiments/research/44/results/length-summary.json)，展示旧样机已有的表现。操作按钮只切换已有数据。

![一次判断与一次学习的两条路径](architecture.svg)

在仓库根目录执行 `python3 -B tools/cognition_figure.py`，可从[绘图代码](../../tools/cognition_figure.py)和实验汇总重新生成 SVG，并同步到现有交互页。
