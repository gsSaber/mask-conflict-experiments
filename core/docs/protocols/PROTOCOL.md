# 方向 2：掩码结构是否导致超出采样方差的训练负迁移？

本文件在第一次数值实验前写定。下面是本轮最小机制筛查，不是顶会论文的完整实验。

## 1. 先区分三个命题

1. 遮住证据之后预测更难：通常成立，但本身不是训练冲突。
2. 两种掩码下的梯度夹角为负：可能成立，但联合目标的驻点也会自然出现梯度相反。
3. 在相同计算预算下，参数共享产生了可定位、可干预、具有实际量级的额外损失：这是要找的现象。

只有 3 有希望成为本研究的核心；1、2 只能作辅助。不同条件分布可以同时由足够表达能力的模型实现，不能预设它们在统计上不相容。

## 2. 最小数据生成过程

四分类目标 Y 均匀分布。条件于 Y，弱线索 S 以 0.75 概率等于 Y，强证据 E 以 0.95 概率等于 Y；错误时分别均匀取其余三个类别，且 S 和 E 条件独立。干扰值 D 独立均匀分布。

干净序列为 `[BOS, prior, S, evidence, E, nuisance, D, query, Y]`。以 1/2 概率交换 evidence 和 nuisance 的两个完整片段，平衡物理位置。

- A：遮住 Y、D，保留 E，预测 Y。
- B：遮住 Y、E，保留 D，预测同一个 Y。
- 两者长度均为 9、mask 数均为 2、监督位置相同、干净样本相同。
- 空白对照：令 E 的可靠性为 0.25，使其完全无信息；两种掩码的 Bayes 条件熵相同。

这是固定 mask 率、单目标的条件去噪诊断任务，不是完整 diffusion 预训练，也不是自然语言 benchmark。

## 3. 排除不可约误差与采样方差

完整联合分布有 4^4 × 2 = 512 个状态，可以精确枚举。先计算每种可见输入的概率和真实后验 P(Y|输入)，合并重复输入，每类恰好 32 个上下文。

主实验每一步精确计算 `0.5 L_A + 0.5 L_B`，无 minibatch、标签或掩码采样；soft target 是对完整 hard-label 总体交叉熵的精确求和，不改变总体目标。使用全部总体状态，因此这里评估的是总体风险，不冒称 held-out 泛化。

主指标为 `excess_A = L_A - H(Y|A)`、`excess_B = L_B - H(Y|B)`，即对真实后验的期望 KL，单位为 nats / target。另报 Bayes accuracy、预测准确率、后验 MSE。

补充运行相同模型、相同每步 64 个输入的 hard-label Monte Carlo 配对训练，判断常规随机估计与精确目标的区别。该比较匹配输入计算量，不声称匹配独立样本信息量。

## 4. 模型、预算、种子

- 2 层双向 Transformer，宽度 48，4 个 attention heads，FFN 宽度 96，无 dropout，全参数 FP32。
- 标准 PyTorch，CPU/MPS/CUDA 后端共用代码；不开自动 CPU fallback。
- seeds = 11, 22, 33, 44, 55；主阶段 600 次 AdamW 更新，weight decay = 0，学习率从 0.002 cosine 降至 0.0002。
- exact 和 Monte Carlo 从同一初始化开始；主阶段保存 0、100、300、600 步。
- 从 exact 第 600 步同一 checkpoint 分支，每组再运行 200 步、学习率 0.0002，所有分支均重置优化器。

分支：继续联合训练、只训 A、只训 B、按证据可见性路由的双输出头、按 S 奇偶性路由的双输出头。最后一项是等参数量 sham 对照；路由只读取输入，不读取标签。两个头都初始化为原输出头，起始函数严格一致。

所有分支每步处理 64 个长度为 9 的输入；只训 A/B 时重复同类总体上下文以匹配前后向计算。单任务分支 100 步另存结果，提供与联合 200 步相同的本任务输入次数。单任务分支仍然忽视另一目标，不能仅凭 specialist 优势宣布联合训练有害。双头分支相对 shared 有少量额外头部计算；双头真路由与 sham 完全同架构、同参数量、同计算形状，报告实际计时。

## 5. 局部冲突探针

在同一 checkpoint 精确计算 g_A、g_B。对 A、B、joint 的梯度分别做全参数归一化 SGD 步，更新 L2 范数固定为 0.01、0.03、0.1；每次从原 checkpoint 重置。保存正向与反向扰动后的总体风险、实际更新范数和一阶预测。

`Delta_(A->B) = L_B(theta - epsilon g_A / ||g_A||) - L_B(theta)`。

必须同时看源任务改善、跨任务恶化、正负扰动的一阶近似、步长缩小时的变化。另按 embedding / block / norm / head 分解梯度内积；这只是定位线索，不自动等同因果机制。近零梯度或 FP32 分辨率附近结果不解释。

## 6. 预先约定的筛查标准

- 实际量级：总体 excess loss 至少 0.01 nats / target，或 Bayes accuracy gap 至少 1 个百分点，才认为本任务中值得优先投入。
- 稳定性：报告全部五个初始化；不把上下文当独立训练重复。使用 seed 级均值、标准差、配对差值；五种子不作强显著性主张。
- 机制候选：信息可见性导致共享表示/输出层的置信度或线索权重耦合。真路由若以同预算稳定改善共享基线，且明显好于 sham、同时不伤另一条件，才算初步干预支持。真路由也没有分离 backbone，失败仅否定此简单干预。
- 不充分证据：单个负余弦、单次 CE 上升、B 比 A 更难、路由只赢 sham 却输 shared、或两个任务最终都接近 Bayes 最优。
- 若 exact 条件下 shared 的两类 excess 都小于 0.01，当前玩具任务不支持有实际量级的结构性冲突。保留负结果，不通过换 seed 或挑 checkpoint 报喜。

## 7. 结果之后才做的扩展

若筛查通过：做冻结/干预相关层、增加/减少容量、扩大种子、学习率与训练时长控制、hard-label 复现，再用受控文本与公开小 dLLM 验证。真实文本必须独立划分 train/probe/test，paired target 保持一致，测 held-out 干预损失及最终生成。自然语言条件熵不可直接知晓，不能照搬本任务的 oracle 扣除。

若筛查不通过：优先重审机制假设或转向更需要组合推理的任务，而不是立刻租卡或上 7B 模型。本轮不会自动延伸到无限量实验。

## 8. 已核对的一手相关工作

- Bringing Stability to Diffusion: Decomposing and Reducing Variance of Training Masked Diffusion Models，ICLR 2026：[论文](https://arxiv.org/abs/2511.18159)，[会议 PDF](https://openreview.net/pdf?id=IobTEbQ3vt)。将 mask pattern、mask rate、data variance 分开；本实验通过精确求期望直接排除这三个随机来源。
- Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models，2025：[论文](https://arxiv.org/abs/2503.09573)。训练估计量、噪声调度是必要比较背景。
- Learnability-Informed Fine-Tuning of Diffusion Language Models，2026 preprint：[论文](https://arxiv.org/abs/2605.22939)。讨论 token 在不同可见上下文下的可学习性；仅发现“缺证据时更难”不构成差异化贡献。
- Denoising Task Routing for Diffusion Models，ICLR 2024：[会议 PDF](https://openreview.net/pdf?id=MY0qlcFcUg)。图像扩散中已有任务路由/负迁移研究，不能把“路由不同去噪任务”本身宣称为新颖。

这是初步定位，尚未完成系统新颖性检索或确认可投稿贡献；上述论文也未统一被称为获奖论文。
