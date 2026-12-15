"""Write the table of all locked policy comparisons from document-level estimates."""

import csv
import json

from .source_policy import POLICIES, ROOT, STATES
from .source_policy_analysis import MODELS
from .source_policy_data import OUT

NAMES = {"mdlm": "MDLM-OWT", "diffugpt": "DiffuGPT-S", "qwen": "Tiny-A2D Qwen3-0.6B"}


def main():
    destination = ROOT / "reports/source-policy"
    lines = [
        "# 来源敏感性能否预测数据增强收益",
        "",
        "三个公开掩码语言模型，每个模型使用同一公开基础权重的 0、64、192 步普通问答预热状态。每个状态按三个适配器种子分别运行三条 64 步继续训练分支，共 81 个分支。全部使用本机 MPS，FP32 冻结主干，训练最后一层注意力的 rank-8 适配器。",
        "",
        "704 对真实 HotpotQA 英文人物简介摘句，放入人为构造且可交换的具名记录。128 对用于预热，192 对用于继续训练，128 对独立诊断，256 对最终测试（192 对出生年份不同，64 对相同）。人物、页面、句子跨划分去重；测试使用未见来源代号和问题措辞。筛出了过去 Dream/iLLaDA 记录涉及的 4,040 个支持页面标题。任务测量双记录中的来源归属；这里的问答是程序构造的，不能视为自然用户提问或不受限生成。",
        "",
        "逐题核验发现一条诊断文档把 1770 年出生、1819 年去世误记为 1819 年出生。依照原协议排除含歧义年份的文档，只从保留池替换这一个页面。修正在查看 Qwen 确认结果前锁定。全部训练和测试输入一致；最终诊断使用修正后的 128 对。所有问句的标签由解析最终文本的独立检查重新验证。具体修复与数值核对见纠错记录。",
        "",
        "## 全部起始状态",
        "",
        "S 是独立诊断集上来源交换引起的有符号 yes 概率变化，越大表示越能按指定来源改变判断。单文档列是基础阅读正确率。三个训练分支的分数均为冲突文档上两种来源归属的答案同时正确的比例。G 是来源交换分支减去普通问答和顺序增强中的较好者。百分数为三个固定种子的均值。区间采用 10,000 次配对文档重采样，在每次重采样内重新取两个对照中的较好者。",
        "",
        "| 家族 | 预热步数 | S | 单文档准确率 | 普通问答配对正确率 | 顺序增强配对正确率 | 来源交换配对正确率 | G（百分点，95%区间） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rules = []
    with (destination / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "family",
                "warmup",
                "S",
                "single_accuracy",
                "policy",
                "paired_test_accuracy",
                "ordinary_test_accuracy",
                "agreement_accuracy",
                "choice_ce",
                "G",
                "G_lower",
                "G_upper",
                "ordinary_delta",
            ]
        )
        for model in MODELS:
            output = json.loads((OUT / model / "analysis.json").read_text())
            for state in STATES:
                r = output["states"][str(state)]
                means = [r["test"][p]["pair"] for p in POLICIES]
                lo, hi = r["G_ci95"]
                cells = [
                    NAMES[model],
                    str(state),
                    f"{r['S']:+.4f}",
                    f"{100 * r['single']:.2f}%",
                ]
                cells.extend(f"{100 * x:.2f}%" for x in means)
                cells.append(f"{100 * r['G']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]")
                lines.append("| " + " | ".join(cells) + " |")
                for policy in ("initial", *POLICIES):
                    m = r["test"][policy]
                    writer.writerow(
                        [
                            model,
                            state,
                            r["S"],
                            r["single"],
                            policy,
                            m["pair"],
                            m["ordinary"],
                            m["agreement"],
                            m["ce"],
                            r["G"],
                            lo,
                            hi,
                            r["ordinary_diff"],
                        ]
                    )
            rule = output["rule"]
            good = ", ".join(map(str, rule["eligible_states"])) or "无"
            status = {
                "inconclusive": "未达到可辨识门槛",
                "not_supported": "可检验，未达到预定收益标准",
                "supported": "达到预定收益标准",
            }[rule["result"]]
            extras = ""
            if "span" in rule:
                extras += f"。合格状态的 S 跨度 {rule['span']:.4f}"
            if "delta" in rule:
                extras += f"。弱减强的增益差 {100 * rule['delta']:+.2f} 个百分点，95% 区间 [{100 * rule['delta_ci95'][0]:+.2f}, {100 * rule['delta_ci95'][1]:+.2f}]"
            rules.append(
                f"- {NAMES[model]}：{status}。单文档准确率至少 65% 的预热步数：{good}{extras}。"
            )
    lines.extend(
        [
            "",
            "## 事前判据",
            "",
            "至少两个起始状态的单文档准确率须达到 65%，且其来源敏感性跨度须达到 .10。满足这两项后才检验收益及弱减强的收益差。最终确认家族为 Tiny-A2D Qwen3-0.6B。",
            "",
            *rules,
            "",
            "每个种子、状态和训练分支共享相同样本日程。每分支处理 1,024 条序列，三个分支的非填充 token 总数逐组精确一致。所有预测及原标签可供重新评分。配对指标要求来源换前、换后两题均答对，预测不随来源改变的模型即使单题准确率尚可，也很容易在这个指标上得低分。",
            "",
            "[事前协议](PROTOCOL.md) · [数据纠错记录](DATA_CORRECTION.md) · [所有指标 CSV](summary.csv) · [复现命令](../mixture-prediction/REPRODUCE.md) · [逐题输出](../../results/source-policy/)",
        ]
    )
    (destination / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
