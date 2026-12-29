# Silin 03D · 让助手在休息时学习，前人怎样做？

Orion · 早期研究公开整理 · 文献调研与实验提议

把白天的经历留到夜间再整理，有个显而易见的好处。用户发来问题时，系统可以马上回答。但如果上午纠正过一个错误，下午又要做同样的事，等到夜里再学就晚了。

这条分歧在很早的个人助手和机器人研究里已经出现过。下面几项工作分别改变了学习时机、学习算法和训练材料。

| 项目 | 做了什么 | 留下的疑问 |
| --- | --- | --- |
| [Calendar Apprentice，1994 年经验报告，第 7–9 页](https://www.ri.cmu.edu/pub_files/pub1/mitchell_tom_1994_2/mitchell_tom_1994_2.pdf#page=7) | 白天记录日程安排，夜间根据既往样本调整第二天会用到的规则 | 多久更新一次才跟得上人的习惯变化？ |
| [Blum 对同一类日程数据的在线学习实验](https://www.cs.cmu.edu/afs/cs/user/avrim/www/Papers/winnow.pdf#page=2) | 一位使用者的 1,685 条记录上，会议地点预测正确率为 75%，原系统为 64% | 算法也换了，无法把差额全归到更新频率上 |
| [SwiftFile，图 3 附近](https://cdn.aaai.org/Symposia/Spring/2000/SS-00-01/SS00-01-023.pdf#page=5) | 把每封邮件更新改成每 30 封更新一次，有些时段的归档推荐明显变差 | 总体均值会遮住使用者连续遇到错误的时段 |
| [Tani 等人的移动机器人，第 5 页](https://www.oist.jp/sites/default/files/2024-03/cnru_ecal97.pdf#page=5) | 保留近期事件，让循环网络演练旧模式，再把两类序列合起来训练 | 演练能保住多少旧能力？生成的序列会不会把旧错误一并巩固？ |

[欧盟 DREAM 项目的结题材料](https://cordis.europa.eu/project/id/640891/reporting)还讨论了机器人如何在休息阶段重组表征。这里最值得借鉴的一点，是把“重读原始经历”和“用当前模型生成一次演练”分开保存。事后再逼真的演练，也不能替代亲历的凭据。

## 留给 Silin 的对照

明确更正先按来源和范围立即生效。空闲时再试着从多次经历里学一个更广的规律。次日换一种没见过的问法，检查候选规律能否少犯一次错，同时重新考旧题，看看牵连了多少无关判断。

这一篇是文献调研和实验提议。后来真正让两个个体整理各自经历的结果，见[第 35 轮](../28-35-prediction/35-sleep.md)。

---

[← 上一篇 03](03-cues.md) · [全部文章](../README.md) · [纯文本](https://raw.githubusercontent.com/micellince/silin-research/main/articles/01-05-memory/03D-sleep.md) · [下一篇 04 →](04-length.md)
