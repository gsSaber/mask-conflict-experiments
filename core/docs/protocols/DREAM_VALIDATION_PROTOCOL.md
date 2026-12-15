# Dream备选模型筛查（2026-11-19，Dream能力评估前制定）

iLLaDA原协议能力筛查未通过。固定的后续接口诊断发现，模型默认先生成推理；空推理前缀下完整证据候选准确率约84–85%，但有上下文mask时仍未过门槛。两份失败结果保留，不启动iLLaDA的依赖能力实验。

下一步使用租卡计划中原有的第二来源备选模型 Dream-org/Dream-v0-Instruct-7B，固定revision 05334cb9faaf763692dcf9d8737c642be2b2a6ae。只做这个额外模型的能力筛查，不遍历模型寻找正结果。维持相同原始数据ID与支持页面隔离，按Dream tokenizer重建等预算视图，长度≤512、decode/encode roundtrip、平衡标签等过滤都在看Dream输出前固定。

使用官方聊天模板，两种原用户措辞均明确小写yes/no，不额外填充think；候选是assistant首个单token的no/yes。Dream官方generation_utils.py将输出logits向右移动，故答案在位置j时读出hidden[j−1]，全文去噪损失同样读取对应前位置。mask_id=151666。先验证batch/padding、选择输出与官方full forward logits的一致性，以及真实CUDA反向。

val是唯一门槛集；两种措辞A≥70%、A−B≥5pp且配对95%下界>0，另报告完整词表及规范化答案。若失败，保留失败，不执行依赖能力的长期训练。

若通过，使用固定probe上的梯度，在原test上做原生最后一层Q/K/V/O、FP32、半径0.02/0.1、A/B/joint正反扰动、配对CE效应及中心差；条件完全同iLLaDA原计划，输出位置按官方移位。

随后三种子11/22/33 × 400有效step，全文随机mask，2篇×2视图、全层rank8 LoRA alpha16，BF16基座、FP32优化器、AdamW无WD、LR1e-4 cosine至1e-5、clip1，与REMOTE_VALIDATION_PROTOCOL其余设置一致。固定400步终点为主，val0/100/200/400候选CE选点为辅；持出固定随机mask全文loss必须记录。

488个未查看确认题的原始ID保持锁定，仅在该模型筛查通过与所有预定训练选择完成后评估；新tokenizer可依据输入过滤减少样本并记录。这不是对iLLaDA失败的预注册复现，属于明确记录的第二阶段模型验证。不得隐藏第一阶段结果或把两个模型当独立训练种子。

实现记录（仍未进行Dream模型能力评估）：首版数据prepare因冒号/句号与换行的BPE合并导致整段roundtrip检查全部失败。修复为将段尾换行与该段一起编码，并用模型tokenizer截取恰好等长且以换行结尾的干扰片段；保留原数据prepare失败日志。这样A/B/C会一起遮段尾换行，比较仍匹配mask预算。所有新输入必须通过canonical roundtrip与支持页面隔离检查。实际计数在data-info.json中记录；不能称两模型输入逐token相同。

真实预检工程修正（仍未评估能力）：首次比较将无attention mask的完整forward与显式全真bool attention mask的读出混在一起，BF16内核差异导致失败。分别比较后，同一attention路径下只选择答案位置的logits最大误差0.015625、候选完全一致；FP32误差约3.86e-5，FP32的两种attention路径在诊断样本上相同。修复预检为完整forward与读出使用相同attention mask，而不是放宽原误差阈值。保留原失败日志与BF16/FP32诊断。科学指标统一使用已锁定的padding bool mask路径，原生有限扰动仍用FP32。

原生FP32干预的计算优化：在已产生首个半径结果后，发现完整前层重复计算占据大多数时间。保留原部分结果，将“仅修改最后一层”的诊断改为缓存完全冻结的前27层输出、mask与RoPE输入。首批结果与完整forward进行严格数值核对；重跑后再与保留的原部分结果核对。所有梯度方向、样本、损失与半径保持原计划。该缓存只用于最后一层的局部干预，全部层LoRA训练不缓存前层。此为工程优化，不是新科学条件或选择性删除结果。

训练输入工程修正：在首种子训练已完成、第二种子正在运行时，审计发现Dream慢速tokenizer的`all_special_ids`仅包含151665/151643/151666，没有包含AddedToken明确标记special的聊天边界151644/151645。原训练代码因此违反“所有特殊token排除”规则。停止该矩阵，原random-11与部分random-22保留，明确不纳入正式训练结论。正式矩阵在独立`training-v2`目录从原始公开权重重新初始化三个原定种子、相同400步与学习率/样本流；eligible集合取`all_special_ids ∪ added_tokens_decoder中special=True的ID`，包括mask。保存每步mask计数、完整排除ID列表及输入不变量检查，最终确认集仍未查看。此前baseline和native-probe始终只遮原定内容/答案，不受此训练eligibility错误影响，保持原始结果。
