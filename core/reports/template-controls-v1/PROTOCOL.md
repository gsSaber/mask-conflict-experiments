# 配对模板对照实验
本方案在本次正式适配和新确认集模型评分之前固定。此前 122 条颜色记录上的前向诊断属于探索。

## 条件与读出
原模板 legacy、说明预测记录真值的 minimal、在同一 minimal 正文前加入定性规则的 rules。术语、长度和句法随提示变化；原模板对 minimal 检验整套改写，rules 对 minimal 检验实际加前缀的总效果，不能隔离额外 token 的位置效应。规则说明无数值可靠性，仍要求跨位置匹配姓名。颜色、动物、城市沿用原单 token 候选，初始词嵌入与输出头冻结。A/B 均监督相同潜在标签；反事实交换仅改查询姓名，不以原硬标签评价反事实。提取对照保留两个不同的报告值，在同一输入上分别询问两个报告者，评价两题同时正确。所有模型与实验臂使用同一套提取探针；它从未作为训练目标。

## 样本与预算
原训练流 1536 对/737，方向估计 192 对/738；沿用固定的 train/probe/test 名字组合划分，模板 0、1 训练，2、3 评估。新确认固定 seed 896031，512 条底层抽样记录，三域合计；对每条在域内轮换四种编码，共 2048 条，逆映射等价的行同组。独立抽样不保证有限模板空间中的表面文本绝不重复。提取集 seed 896032，512 对报告冲突记录，来自 test 名字组合。另对旧 384 对原模板结果做全测试集重放核验。不同模板序列长度不同，同一 seed 的样本 ID、目标、有效更新次数和预算匹配；记录 token 数，不能解读为 FLOP 完全相同。

每个公开基座（MDLM-OWT、DiffuGPT-S）× 每种模板 × 适配器种子 11/22/33 从原始模型开始。最后一层注意力 rank-8 LoRA，FP32，训练阶段 160 步 joint，batch 16 对，AdamW lr .001；同一点分叉 100 步 joint/only_A/only_B，lr .0005，种子+81 的相同日程，保留损失权重 .5。初始权重、日程和最终参数均记录。160 步时，独立 probe 估计 A、B、joint 方向，归一化后在 LoRA 坐标以 L2 半径 .05、.2 做正反扰动，在新确认集的 512 条原编码记录上测损失，验参数还原。A/B 双向互害要求两方向均自己降、对方升，且相应中心差同号。

## 解释和统计
主要指标为 260 步联合检查点、S≠E 子集，仅将 A 中指定姓名换成另一人后，可见报告值相对初估值的有符号对数几率变化。已知真后验为 log(57)，来源完全盲为 0。主要对比 minimal−legacy、rules−minimal，每个模型单报。先对同一潜在记录的固定适配种子与循环置换平均，再配对重采样底层记录 5000 次；区间为名义 95%，不作多重校正。提取问题以原始题对为单位。提取门槛固定为两问均正确率 ≥70% 且名义区间下界 >50%（实际能力标准，不是随机猜测率）。两视图 blind-to-model KL 都低于 .02 nat 作为实用近似标准。即使门槛失败也完成并报告全部运行；失败时不归因为已证实的角色盲机制。真实后验 KL、来源交换 TV、单视图续训与一步损失为辅助证据。固定训练模板后对其他两种推理措辞的交叉读出作为次要诊断，区分训练条件与推理提示。数据与种子数有限，不能外推到未测检查点。

## 运行顺序
在 core/ 目录，先按照[运行说明](REPRODUCE.md)准备原模板测试分数与模型权重。之后运行以下命令。
```sh
mkdir -p results/template-controls-v1
../.venv/bin/python -m mask_conflict.template_controls_verify > results/template-controls-v1/data-verification.json
../.venv/bin/python -m mask_conflict.template_controls_run --smoke
../.venv/bin/python -m mask_conflict.template_controls_run
../.venv/bin/python -m mask_conflict.template_controls_report --out results/template-controls-v1 --report reports/template-controls-v1
```
