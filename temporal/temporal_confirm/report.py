"""Summaries and manuscript tables from the frozen analysis, for any observed outcome."""

from .common import OUT, REPORT, STATES, read


def pct(x):
    return f"{100 * x:.1f}"


def effect(e):
    x, y = e["ci95"]
    return f"{100 * e['mean']:+.1f} [{100 * x:+.1f}, {100 * y:+.1f}]"


LABELS = {"templama": "TempLAMA", "situated": "SituatedQA"}


def main():
    data = {k: read(OUT / k / "analysis.json") for k in ("situated", "templama")}
    dec = read(OUT / "dev-selectors.json")
    lines = [
        "# 答案格式与跨日期判断：独立确认",
        "",
        "研究问题是在给定两个允许答案的日期问答服务中，按输出格式或首个词元正确率来挑检查点，会不会和按日期选择答案得出不同决策。35 道先导题及其全部结果只用于形成假设和选择检查点。下面是全新的留出数据；选择模型、阈值、主对照与分析脚本均在评分前锁定。协议为本地事前记录。",
        "",
        "| 新问题 | 题数 | 基础模型混合双文档配对正确率 | 三终点均值 | 配对差，百分点 [95% 区间] | 合法字母变化 | 混合减单篇的变化 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, a in data.items():
        p = a["contrasts"]["both_pair"]
        lines.append(
            f"| {LABELS[k]} | {a['n']} | {pct(p['base'])}% | {pct(p['endpoint_mean'])}% | {effect(p['change'])} | {effect(a['contrasts']['both_valid']['change'])} | {effect(a['mixed_minus_single_change'])} |"
        )
    lines += [
        "",
        "“配对正确”要求同一问题在新旧两个日期都答对；主指标先平均选项与文档调序下的二选一概率。区间按独立实体重采样，每题先平均三个固定适配器种子。两套样本和多个种子不代表更多基础模型。",
        "",
        "## 事前选中的检查点在新题上怎样表现",
        "",
        "| 新数据 | 开发集选择规则 | 选中状态 | 留出混合配对正确率 | 配对规则相对它的差值 | 单次呈现下的配对差值 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k, a in data.items():
        for key, label in [
            ("format", "合法格式"),
            ("native_answer", "全词表首词元正确率"),
            ("single_record_pair", "单篇二选一配对"),
            ("mixed_one_date", "混合二选一、逐日期"),
            ("mixed_two_dates", "混合二选一、配对"),
        ]:
            d = a["decisions"][key]
            s = d["choice"]
            lines.append(
                f"| {LABELS[k]} | {label} | {s} | {pct(a['states'][s]['both_pair'])}% | {effect(d['both_pair'])} | {effect(d['both_matched_single_presentation_pair'])} |"
            )
    lines += [
        "",
        "开发集四个状态只有两个不同的获选结果。三个终点的合法字母率都是 100%，按固定平局次序选择 11；全词表首词元正确率也选择 11。单篇配对和混合逐日期的二选一指标与混合配对规则同样选择 base。不能据此主张复杂配对规则胜过这些较便宜的选择器。单次呈现指标对两个日期采用相同的选项位置与文档顺序，分别判断，再在四种可能的固定布局间取平均，评估时每个日期只用一次前向。",
        "",
        "## 同一组输出换一种服务接口",
        "",
        "| 数据 | 模型 | 双文档单次二选一配对 | 双文档不限制词表的单次配对 | 首词元正确 | 首词元合法 | 单文档配对 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for k, a in data.items():
        for name in STATES:
            v = a["states"][name]
            lines.append(
                "| "
                + " | ".join(
                    [LABELS[k], name]
                    + [
                        pct(v[q]) + "%"
                        for q in (
                            "both_matched_single_presentation_pair",
                            "both_native_matched_pair",
                            "both_native_correct",
                            "both_valid",
                            "single_pair",
                        )
                    ]
                )
                + " |"
            )
    lines += [
        "",
        "后两种首词元指标按每次呈现计算。自由生成答案正文、实体抽取及开放网络检索均没有在此比较。选择检查点时要先确定实际应用如何解码、如何判分。",
        "",
        "## 数据与通过标准",
        "",
    ]
    for k, a in data.items():
        fr = read(OUT / k / "freeze.json")
        lines.append(
            f"- {LABELS[k]}：{a['n']} 个独立实体。主假设联合门槛{'通过' if a['replicated'] else '未通过'}；选模收益门槛{'通过' if a['decision_gate'] else '未通过'}；样本量、格式增幅、混合双日期下降、相对单篇下降四项依次为 {'、'.join('通过' if good else '未通过' for good in a['gate'].values())}。"
        )
    lines += [
        "",
        "SituatedQA 为官方测试集中按来源可核验性筛选的子集；两个日期的真实历史资料包括当时版本的结构化字段及有明确日期的出版物的事实摘要。TempLAMA 从官方测试集中选取 48 个独立主体和唯一年度答案，平衡九类关系；两份材料由公开知识库年度事实生成。它验证跨数据来源的双日期判别，不能当作自然新闻或开放生成。此前预训练可能接触公开事实。研究只涉及一个 Dream 基础权重和此前固定的三个继续训练终点，不能识别大模型的内部来源盲机制。",
        "",
        "[研究协议](PROTOCOL.md) · [独立复算说明](REPRODUCE.md)",
    ]
    lines += [
        "",
        "## 两次调用的补充检验",
        "",
        "若只能使用某个已适配模型，每个日期额外调用一次时可以交换选项，也可以交换文档。先把概率对齐到答案身份再平均，两个方案消耗的前向次数相同。旧开发集三个适配器均值选择了交换选项；这一附加问题在已看过 TempLAMA 主指标后提出，真实材料的检验在看到其任何模型读出前锁定。",
        "",
        "| 数据 | 交换选项：配对正确率 | 交换文档：配对正确率 | 四种布局全平均 | 等成本差值，百分点 [95%区间] |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in LABELS:
        q = read(OUT / name / "order-budget.json")
        v = q["endpoint_mean"]
        lines.append(
            f"| {LABELS[name]} | {pct(v['swap_options'])}% | {pct(v['swap_documents'])}% | {pct(v['four'])}% | {effect(dict(mean=q['equal_cost_gain'], ci95=q['ci95']))} |"
        )
    lines += [
        "",
        "配对校正的实用价值与能否预先挑中更好的两调用方案是两个问题。仅把四种布局都跑完所获得的改善，还包含额外计算成本。[补充分析说明](ORDER_BUDGET.md)",
    ]
    check = read(OUT / "integrity.json")
    lines += ["", "### 跨资料实体复核", ""]
    for name in LABELS:
        h = check["panels"][name]
        lines.append(
            f"- {LABELS[name]} 去掉跨角色出现的队名关联题后，保留 {h['sensitivity_n']} 个实体；合法格式变化 {100 * h['format_change']:+.1f} 个百分点，双日期配对变化 {100 * h['mixed_pair_change']:+.1f} 个百分点。"
        )
    lines += ["", "### 算力与资源", ""]
    seconds = 0.0
    peak = 0.0
    for name in LABELS:
        for state in STATES:
            run = read(OUT / name / "scores" / f"{state}.json")
            seconds += run["seconds"]
            peak = max(peak, run["diagnostics"]["max_sampled_mps_driver_bytes"])
    lines.append(
        f"8 次 Dream 7B 状态/数据组合全部在 Mac 本机运行，前向计时合计 {seconds / 60:.1f} 分钟；最高采样 MPS 驱动分配 {peak / 2**30:.2f} GiB。该采样值只反映设备驱动分配，不能直接当作整机总内存或其他训练任务的硬件需求。"
    )
    (REPORT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
