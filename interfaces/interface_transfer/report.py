"""Tables from complete outputs, including reading gates and failures."""

from .common import OUT, REPORT, STATES, read, pairs

NAMES = {"situated": "SituatedQA", "templama": "TempLAMA"}


def pct(x):
    return f"{100 * x:.1f}%"


def change(x):
    lo, hi = x["ci95"]
    return f"{100 * x['mean']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def main():
    q = read(OUT / "qwen-analysis.json")
    g = read(OUT / "generation-analysis.json")
    decomp = read(OUT / "layout-diagnostic.json")
    lines = [
        "# 结论是否随模型和回答接口改变",
        "",
        "固定上轮的两套独立实体，不再训练。对同一批问题，这次改变的是模型或回答方式。所有新输出前已锁定主要判据。这两套问题此前已用于 Dream 字母读出，此处没有把它们计作新数据集。",
        "",
        "## 直接回答，没有候选列表",
        "",
        "比较此前开发集选出的两个 Dream 检查点。每个实体在单篇和双篇条件下各问两个日期。双篇对两个日期使用同一由题目哈希指定的文档顺序。官方迭代扩散生成器每次生成 16 个词元，8 步，确定性置信度解码。计分前按第一个结束词元截断，所有原始生成文本与词元保留。",
        "",
        "| 数据 | 状态 | 单篇精确配对 | 双篇精确配对 | 双篇逐日期精确 | 双篇唯一答案片段配对 | 双篇输出为空 / 未遇停止符 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for p, label in NAMES.items():
        a = g["panels"][p]
        for s in ("base", "11"):
            v = a["states"][s]
            flags = a["output_flags"][s + "/both"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        label,
                        s,
                        *[
                            pct(v[k])
                            for k in (
                                "single_exact_pair",
                                "both_exact_pair",
                                "both_exact_date",
                                "both_span_pair",
                            )
                        ],
                        f"{flags['empty']} / {flags['no_stop']}（共 {flags['n']} 条）",
                    ]
                )
                + " |"
            )
    lines += [
        "",
        "按实体配对重采样，差值为基础模型减种子 11（百分点）。精确匹配只接受规范化后完整回答等于金标别名；唯一片段匹配允许回答包含额外文字，但不得同时包含另一日期的答案。",
        "",
    ]
    for p, label in NAMES.items():
        a = g["panels"][p]
        v = a["base_minus_11"]
        lines.append(
            f"- {label}（{a['n']} 题）：双文档精确配对差 {change(v['both_exact_pair'])}；唯一答案片段配对差 {change(v['both_span_pair'])}；混合减单篇的增益差 {change(v['selective_exact'])}。事前的选模外推标准{'通过' if a['selector_extension'] else '未通过'}，选择性双文档退化标准{'通过' if a['selective_extension'] else '未通过'}。"
        )
    lines += [
        "",
        "## 第二个检查点家族",
        "",
        "Tiny-A2D Qwen3-0.6B 的三次 160 步随机掩码继续训练与 Dream 的 400 步运行具有不同的参数规模、训练样本和模板。只在家族内做配对比较。Qwen 按发布配置读取 mask 同位置，使用非思考聊天模板和结尾 Answer:；Dream 使用上一位置读出。四个固定历史题分别验证各模型状态。",
        "",
        "| 数据 | 状态 | 单篇逐日期正确率 | 混合配对正确率 | 混合首词元为 A/B | 混合首词元正确 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for p, label in NAMES.items():
        a = q["panels"][p]
        for s in STATES:
            v = a["states"][s]
            lines.append(
                "| "
                + " | ".join(
                    [
                        label,
                        s,
                        *[
                            pct(v[k])
                            for k in (
                                "single_acc",
                                "both_pair",
                                "both_valid",
                                "both_native_correct",
                            )
                        ],
                    ]
                )
                + " |"
            )
    lines += [
        "",
        "格式、配对判断和单篇阅读门槛分别检验。以下训练效应在每题先平均三个终点，再减去基础模型。",
        "",
    ]
    for p, label in NAMES.items():
        a = q["panels"][p]
        c = a["changes"]
        lines.append(
            f"- {label}：格式变化 {change(c['both_valid'])}，双日期配对变化 {change(c['both_pair'])}，混合减单篇的变化 {change(c['mixed_minus_single_pair'])}。联合标准{'通过' if a['result'] == 'replicated' else '未通过'}。"
        )
    lines += [
        "",
        "## 方向还在，答案是否越过判别边界？",
        "",
        "把同一布局下旧答案相对新答案的对数几率记为 z。旧日期与新日期之间的半差 g 衡量方向，半和 b 衡量该布局下跨日期的平均偏好。两个日期都选对需要 g > |b|（实现保留相同的极小平局带）。方向正确但没有越过边界，与方向本身错误，可以从输出中区分。这一代数分解不定位网络内部原因。",
        "",
        "| 模型 / 数据 | 固定布局配对成功变化 | 日期方向不正确的份额变化 | 方向正确但未越界的份额变化 |",
        "|---|---:|---:|---:|",
    ]
    for family in ("dream", "qwen"):
        for p, label in NAMES.items():
            v = decomp[family][p]
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"{family} / {label}",
                        *[
                            change(v[k]["change"])
                            for k in (
                                "pair_success",
                                "nonpositive_date_direction",
                                "positive_but_insufficient",
                            )
                        ],
                    ]
                )
                + " |"
            )
    lines += [
        "",
        "探索性单参数校正只从先导集估计每个状态的全局 A/B 偏好，在 SituatedQA 与 TempLAMA 上的固定布局增益分别为 "
        + change(decomp["dream"]["situated"]["global_centering_gain"])
        + " 和 "
        + change(decomp["dream"]["templama"]["global_centering_gain"])
        + " 个百分点。观察到的偏好变化不能简化为一个到处有效的字母偏置校正。",
        "",
        "短答案生成只比较先前选定的一对 Dream 检查点、一个固定解码预算和一个提示形式。直接生成检验将候选标签、回答格式和解码过程一起改变，不隔离其中某个因素。不能外推为长文本生成质量；Qwen 结果也不能隔离模型大小与适配方案的作用。",
        "",
        "[主要方案](PROTOCOL.md) · [探索性分解方案](READOUT_DIAGNOSTIC.md) · [逐条生成文本](generated-answers.csv) · [复算说明](REPRODUCE.md)",
    ]
    decision = read(OUT / "open-decision.json")
    lines += [
        "",
        "## 在开发集直接生成答案来选模型",
        "",
        "在查看本轮任何生成文本或测试结果之前，追加锁定了一个与实际接口一致的选模对照。这次用原 35 个开发主体、两个日期、不提供选项，比较基础模型和种子 11。它必然与两条旧规则之一选到同一状态。开发集配对精确正确率为 "
        + pct(decision["development_scores"]["base"])
        + "（基础模型）和 "
        + pct(decision["development_scores"]["11"])
        + "（种子 11），实际选择 "
        + decision["chosen"]
        + "。",
    ]
    for p, label in NAMES.items():
        d = decision["panels"][p]
        lines.append(
            "- "
            + label
            + "：选择的模型对另一候选模型的生成答案配对正确率优势为 "
            + change(d["exact_gain"])
            + " 个百分点；唯一片段的差为 "
            + change(d["span_gain"])
            + " 个百分点。预定决策标准"
            + ("通过" if d["decision_gain"] else "未通过")
            + "。"
        )
    lines += [
        "",
        "[开发集选模附加协议](GENERATION_SELECTION.md) · [按回答接口展示的检查点对比图](checkpoint-choice.pdf)",
    ]
    import csv, hashlib

    with (REPORT / "generated-answers.csv").open() as f:
        raw = {
            (r["panel"], r["id"], r["state"], r["condition"], r["date"]): r
            for r in csv.DictReader(f)
        }
    from .analysis import normalized

    for panel, label in NAMES.items():
        counts = {}
        for state in ("base", "11"):
            both = 0
            for row in pairs(panel):
                for date in row["dates"]:
                    text = (
                        " "
                        + normalized(
                            raw[panel, str(row["id"]), state, "both", date]["response"]
                        )
                        + " "
                    )
                    named = all(
                        any(" " + normalized(a) + " " in text for a in aliases)
                        for aliases in row["aliases"]
                    )
                    both += int(named)
            counts[state] = both
        n = 2 * len(pairs(panel))
        lines.append(
            f"- {label} 的 {n} 条双文档直接回答中，基础模型有 {counts['base']} 条同时写出两个备选实体或值，适配器有 {counts['11']} 条。严格和唯一片段计分会扣除同时提及两者的回答，包含对照解释的文本不等同于事实一定说反。"
        )
    lines += [
        "",
        "### 逐题例子",
        "",
        "每个面板在两个检查点精确配对判定有差异的题中，按固定题号散列顺序展示第一题。例子帮助核对计分，不参与假设判定和模型选择。",
    ]
    for panel, label in NAMES.items():
        candidates = []
        for p in pairs(panel):
            r = {
                s: [raw[panel, str(p["id"]), s, "both", d] for d in p["dates"]]
                for s in ("base", "11")
            }
            if all(y["exact"] == "True" for y in r["base"]) != all(
                y["exact"] == "True" for y in r["11"]
            ):
                candidates.append((p, r))
        if not candidates:
            lines.append(f"- {label} 没有配对判定不同的例子。")
            continue
        p, r = min(
            candidates,
            key=lambda x: hashlib.sha256(
                ("illustration|" + str(x[0]["id"])).encode()
            ).hexdigest(),
        )
        fmt = lambda x: " / ".join(
            (v["response"].strip().replace("\n", " ") or "〈空〉") for v in x
        )
        lines += [
            "",
            f"**{label}** {p['question']}",
            f"- 查询日期：{' / '.join(p['dates'])}。金标：{' / '.join(p['answers'])}。",
            f"- 基础模型输出：{fmt(r['base'])}。",
            f"- 种子 11 输出：{fmt(r['11'])}。",
        ]
    (REPORT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
