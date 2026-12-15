# 来源可靠性的事前预测

## 结论

在原来的两层 Transformer、弱绝对位置初始化和 600 步预算下，五个种子全部通过固定的同输入分布检验。模型能读取原输入中的来源标记；共享模型的行为却接近只使用可见值和弱线索的最优预测。给可见值附上零初始化、可学习的真实来源嵌入后，两环境的 A 预测分布按真实后验分开。给相同位置附同规模嵌入产生的差异很小。

## 总体损失

下表都是 nats/target。理论在拟合前根据生成分布确定；实测为五个独立初始化的终点平均。每步相同的 32 + 32 个输入，调整的是两视图在训练损失中的相对权重。

| A 损失权重 | A 正确率参数 | 理论 A / B | 实测 A / B | 两项误差均不超过 .01 的种子 |
|---:|---:|---:|---:|---:|
| .25 | .95 | .389663 / .035561 | .389667 / .035560 | 5/5 |
| .50 | .95 | .220505 / .137894 | .220498 / .137902 | 5/5 |
| .75 | .95 | .088582 / .367540 | .088646 / .367345 | 5/5 |
| .70 | .75 | .029789 / .137894 | .029790 / .137907 | 5/5 |

参考条件 .50/.95 已用于原论文。其余三个条件是本轮新预测。图中曲线是固定理论在权重区间内的连续预测，空心点是五个种子的训练终点，仅为可见性做水平错开。四个条件的全部 40 个“种子 × 视图”风险值中，最大绝对误差约 .000262 nat。

## 同一输入上的来源干预

比较 .50/.95 与 .70/.75。它们共享池化可靠性 .60。独立训练模型后，按相同 token 序列对齐，每个视图均匀平均 32 个不同输入的概率总变差距离。真实 A 后验的距离为 .298652，真实 B 后验的距离为 0。两环境的 A 条件熵本身不同，所以等价性应看预测概率，而不能要求两个环境各自的 A 超额损失相等。

| 模型分支 | A 距离均值 | A 距离的种子范围 | B 距离均值 |
|---|---:|---:|---:|
| 原共享模型 | .000161 | .000071–.000280 | .000127 |
| 位置标签对照 | .000223 | .000130–.000367 | .000181 |
| 真实来源标签 | .298650 | .298558–.298697 | .002826 |

四个风险条件 × 五个种子的共享训练，加上两种匹配环境中各两个标签分支 × 五个种子，共 40 次训练。CPU FP32。有限总体的风险计算是精确期望，种子范围反映优化变动。理论只刻画受限预测器；本实验给出这个神经网络在指定预算下的行为检验，无法从输出唯一反推内部表示。

[固定协议](PROTOCOL.md) · [按种子风险](seed-results.csv) · [同输入距离](distances.csv) · [矢量图](predictions.pdf) · [运行说明](REPRODUCE.md)

## Manuscript wording

The source-blind model predicts both view risks before fitting. When the A coefficient in the training loss changes from 0.25 to 0.75 at fixed channel reliabilities, the predicted excesses change from 0.38966/0.03556 to 0.08858/0.36754 nats (A/B). The endpoint means in five matched fits are 0.38967/0.03556 and 0.08865/0.36735. We also held the pooled reliability at 0.60 while varying the A coefficient and the true A reliability together. On aligned A inputs the mean total variation between the two shared models was 0.00016, compared with 0.29865 between the true posteriors. Providing the source relation yielded a distance of 0.29865; equally sized position tags yielded 0.00022. These predictions concern the specified finite generator and 600-step optimization regime.
