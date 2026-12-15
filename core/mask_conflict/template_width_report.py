"""Recompute the wider-panel comparison from saved row log probabilities."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .template_controls_report import interval
from .template_controls_run import atomic_json
from .template_width_data import ARMS, EXTRACTION_N, NATURAL_N, NEW
from .template_width_run import MODELS, OUT, REPORT, V1, families

PANELS = ("old", "new")
CONTRASTS = (("legacy", "minimal"), ("minimal", "rules"))
FIELD_NAMES = ("role", "kl_a", "kl_b", "blind_a", "blind_b", "tv")
ARM_NAMES = {"legacy": "原指令", "minimal": "明确真值", "rules": "明确真值＋规则"}


def arrays(lp, rows):
    # [record, shift, view, seed, answer]; invert each label rotation before gathering.
    n = len(rows)
    if lp.shape != (n, 4, 3, 3, 4):
        raise ValueError(lp.shape)
    aligned = np.stack([np.roll(lp[:, k], -k, axis=-1) for k in range(4)], axis=1).astype(float)
    assert np.isfinite(aligned).all() and np.allclose(np.exp(aligned).sum(-1), 1, atol=1e-6)
    s, e, d = np.array([[r[k] for r in rows] for k in ("s", "e", "d")])
    match = np.arange(4)[None, :]
    prior = np.where(s[:, None] == match, 0.75, 0.25 / 3)

    def posterior(v, reliability):
        joint = prior * np.where(v[:, None] == match, reliability, (1 - reliability) / 3)
        return joint / joint.sum(1, keepdims=True)

    A, B, cf = (aligned[:, :, k, :, :] for k in range(3))

    # Expectation over independent data draws; keep all shifts and seeds of a record together.
    def kl(q, logp):
        return (q * (np.log(q) - logp.mean(axis=(1, 2)))).sum(-1)

    delta = (A - cf).mean(axis=(1, 2))
    role = delta[np.arange(n), e] - delta[np.arange(n), s]
    return {
        "role": np.where(s != e, role, np.nan),
        "kl_a": kl(posterior(e, 0.95), A),
        "kl_b": kl(prior, B),
        "blind_a": kl(posterior(e, 0.60), A),
        "blind_b": kl(posterior(d, 0.60), B),
        "tv": (0.5 * np.abs(np.exp(A) - np.exp(cf)).sum(-1)).mean(axis=(1, 2)),
    }


def panel_data(out, model, panel, natural, extract):
    outputs = {a: {key: np.full(len(natural), np.nan) for key in FIELD_NAMES} for a in ARMS}
    paired = {a: np.full(len(extract), np.nan) for a in ARMS}
    for a in (*ARMS, "extract"):
        source = extract if a == "extract" else natural
        counts = np.zeros(len(source), int)
        for fam in families(panel):
            with np.load(out / model / f"{panel}-{fam}-{a}.npz") as f:
                ids, lp = f["ids"], f["lp"]
            key = "new_family" if panel == "new" else "template"
            assert np.array_equal(ids, np.flatnonzero([r[key] == fam for r in source]))
            counts[ids] += 1
            rr = [source[i] for i in ids]
            if a == "extract":
                assert lp.shape == (len(ids), 1, 2, 9, 4)
                assert np.isfinite(lp).all() and np.allclose(np.exp(lp).sum(-1), 1, atol=1e-6)
                y = np.array(
                    [[r["e"], r["d"]] if r["designated"] == 0 else [r["d"], r["e"]] for r in rr]
                )
                ok = (lp[:, 0].argmax(-1) == y[:, :, None]).all(axis=1)
                for i, arm in enumerate(ARMS):
                    paired[arm][ids] = ok[:, 3 * i : 3 * i + 3].mean(1)
            else:
                for k, v in arrays(lp, rr).items():
                    outputs[a][k][ids] = v
        assert (counts == 1).all()
    return outputs, paired


def aggregate(out, previous_run=V1):
    raw = json.loads((out / "records.json").read_text())
    rows, ext = raw["natural"], raw["extraction"]
    assert len(rows) == NATURAL_N and len(ext) == EXTRACTION_N
    subset = np.array([r["s"] != r["e"] for r in rows])
    assert subset.sum() >= 1200
    # Secondary overlap check on the previous 512-item confirmation set.
    with gzip.open(previous_run / "mdlm/legacy/data.json.gz", "rt") as f:
        previous = json.load(f)["test_base"]

    def surface(r, v):
        return (r["template"], r["domain"], tuple(r["names"]), r["designated"], r["s"], r[v])

    previous_a = {surface(r, "e") for r in previous}
    previous_b = {surface(r, "d") for r in previous}
    novel = np.array(
        [surface(r, "e") not in previous_a and surface(r, "d") not in previous_b for r in rows]
    )
    result = {}
    by_cell = []
    for model in MODELS:
        panels = {}
        diffs = {}
        for panel in PANELS:
            scores, ext_scores = panel_data(out, model, panel, rows, ext)
            stage = {}
            for arm in ARMS:
                a = scores[arm]
                assert np.array_equal(np.isfinite(a["role"]), subset)
                stage[arm] = {k: float(np.nanmean(v)) for k, v in a.items()}
                stage[arm]["both_correct"] = interval(ext_scores[arm])
                stage[arm]["near_blind"] = max(stage[arm]["blind_a"], stage[arm]["blind_b"]) < 0.02
            contrasts = {}
            for lo, hi in CONTRASTS:
                label = f"{hi}-{lo}"
                d = scores[hi]["role"] - scores[lo]["role"]
                diffs[panel, label] = d
                contrasts[label] = interval(d)
                for f in families(panel):
                    mask = (
                        np.array(
                            [r["template" if panel == "old" else "new_family"] == f for r in rows]
                        )
                        & subset
                    )
                    for dom in (-1, 0, 1, 2):
                        keep = (
                            mask
                            if dom == -1
                            else mask & np.array([r["domain"] == dom for r in rows])
                        )
                        c = interval(d[keep])
                        by_cell.append(
                            dict(
                                model=model, panel=panel, family=f, domain=dom, contrast=label, **c
                            )
                        )
            panels[panel] = {"conditions": stage, "contrasts": contrasts}
        change = {}
        nonoverlap = {p: {} for p in PANELS}
        for lo, hi in CONTRASTS:
            label = f"{hi}-{lo}"
            change[label] = interval(diffs["new", label] - diffs["old", label])
            for p in PANELS:
                nonoverlap[p][label] = interval(diffs[p, label][novel])
        result[model] = {
            "panels": panels,
            "difference_in_differences": change,
            "v1_nonoverlap_sensitivity": nonoverlap,
        }
    return result, by_cell


def ic(x):
    return f"{x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"


def plot_rules(report, results, cells):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharex=True, sharey=True, layout="constrained")
    labels = ["Prior wordings, pooled", "New wordings, pooled"] + [
        f"New wording {i + 1}" for i in range(len(NEW))
    ]
    for ax, (m, title) in zip(axes, zip(MODELS, ("MDLM", "DiffuGPT-S")), strict=True):
        cs = [results[m]["panels"][p]["contrasts"]["rules-minimal"] for p in PANELS]
        cs += [
            x
            for x in cells
            if x["model"] == m
            and x["panel"] == "new"
            and x["domain"] == -1
            and x["contrast"] == "rules-minimal"
        ]
        ax.axvline(0, color="#697684", linewidth=1, linestyle="--")
        ax.axhline(1.5, color="#c8d2d9", linewidth=0.7)
        for i, x in enumerate(cs):
            ax.plot([x["lo"], x["hi"]], [i, i], color="#175e82" if i < 2 else "#576875", lw=2)
            ax.scatter(
                x["mean"],
                i,
                s=34 if i < 2 else 23,
                color="#175e82" if i < 2 else "#576875",
                zorder=3,
            )
        ax.set_title(title, loc="left", weight="bold")
        ax.set_yticks(range(len(labels)), labels)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.12)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Does adding the channel rule change source sensitivity?", fontsize=15, weight="bold"
    )
    fig.supxlabel("Paired change in signed log odds (mean and nominal 95% interval)", fontsize=10)
    fig.savefig(report / "rule-effects.png", dpi=165)
    plt.close(fig)


def write_report(out, report):
    if not (out / "completed.json").is_file():
        raise RuntimeError("Incomplete score matrix")
    res, cells = aggregate(out)
    report.mkdir(exist_ok=True, parents=True)
    atomic_json(report / "summary.json", res)
    with (report / "by-wording-domain.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(cells[0]))
        w.writeheader()
        w.writerows(cells)
    lines = [
        "# 扩样后的来源姓名交换与新措辞测试",
        "",
        (
            "两个模型各用原实验的 3 个训练条件 × 3 个固定联合终点，只做推理。"
            "同一底层记录在原两种措辞面板和新六种措辞面板各出现一次；每个面板内轮换四种类别词，"
            "每次匹配相应训练条件。主指标在初估与指定报告值不同的记录上测量：固定值和位置，"
            "交换指定者后，可见值相对初估的对数几率应改变多少。真后验为 +4.043，完全忽略姓名为 0。"
        ),
        "",
        "## 主要配对差异",
        "",
        "名义 95% 配对 bootstrap 区间，固定模型种子与措辞。差中之差是在同一底层记录上计算新面板的模板效应减去旧面板的模板效应。",
        "",
        "| 模型 | 对比 | 原两种措辞 | 新六种措辞 | 新减旧的配对差中之差 | 区间半宽，旧 / 新 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m, obj in res.items():
        for lo, hi in CONTRASTS:
            key = f"{hi}-{lo}"
            a, b = (obj["panels"][p]["contrasts"][key] for p in PANELS)
            lines.append(
                f"| {m} | {ARM_NAMES[lo]} → {ARM_NAMES[hi]} | {ic(a)} | {ic(b)} | "
                f"{ic(obj['difference_in_differences'][key])} | {(a['hi'] - a['lo']) / 2:.3f} / {(b['hi'] - b['lo']) / 2:.3f} |"
            )
    lines += [
        "",
        "旧面板的抽样精度可与上次 157 条冲突记录的区间比较。下面的逐措辞表检查均值是否掩盖了方向相反的结果。",
        "",
        "## 六套新措辞分别估计的来源反应差",
        "",
        "数据按领域和初估是否冲突分层随机分配到六种措辞。下表是固定措辞的逐组结果，各组使用不同的底层记录；对应的分领域结果见 CSV。",
        "",
        "| 新措辞 | 冲突样本 | MDLM，明确真值减原 / 规则减明确真值 | DiffuGPT-S，同两项 |",
        "|---|---:|---:|---:|",
    ]
    for f in range(len(NEW)):
        selected = [
            x for x in cells if x["family"] == f and x["panel"] == "new" and x["domain"] == -1
        ]
        lines.append(
            f"| {f + 1} | {selected[0]['n']} | "
            + " | ".join(" / ".join(ic(x) for x in selected if x["model"] == m) for m in MODELS)
            + " |"
        )
    lines += [
        "",
        "## 预测及报告提取",
        "",
        (
            "KL 用未筛选的全部自然记录，每底层记录先平均种子与四种类别词映射。"
            "原值 KL 来自角色已知后验，盲解 KL 来自池化可靠性 0.60 的后验。"
            "提取对照的两份报告不同，同条记录查询两人，双对才计成功；表内为百分比。"
        ),
        "",
        "| 模型 | 面板 | 条件 | 来源反应 | 原值 KL A / B | 盲解 KL A / B | 提取双对 %（95% 区间） |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for m, obj in res.items():
        for p in PANELS:
            for a, r in obj["panels"][p]["conditions"].items():
                z = r["both_correct"]
                lines.append(
                    f"| {m} | {p} | {ARM_NAMES[a]} | {r['role']:+.3f} | {r['kl_a']:.3f} / {r['kl_b']:.3f} | "
                    f"{r['blind_a']:.3f} / {r['blind_b']:.3f} | {100 * z['mean']:.2f} [{100 * z['lo']:.2f}, {100 * z['hi']:.2f}] |"
                )
    lines += [
        "",
        "## 去除与上一轮题面重复的敏感性检查",
        "",
        "作为补充，按原模板比较本轮输入与上一轮 512 条测试记录。如果 A 或 B 有任一视图题面重复，则两个面板同时剔除该底层记录。该分析不改变主检验。",
        "",
        "| 模型 | 对比 | 剩余冲突记录 | 旧措辞 | 新措辞 |",
        "|---|---|---:|---:|---:|",
    ]
    for m, obj in res.items():
        for lo, hi in CONTRASTS:
            key = f"{hi}-{lo}"
            a, b = (obj["v1_nonoverlap_sensitivity"][p][key] for p in PANELS)
            lines.append(
                f"| {m} | {ARM_NAMES[lo]} → {ARM_NAMES[hi]} | {a['n']} | {ic(a)} | {ic(b)} |"
            )
    lines += [
        "",
        "## 范围与复算",
        "",
        (
            "自然抽样 4,800 条（两面板共享），另有 1,536 个报告提取对。抽样单位为生成器的独立随机抽取，"
            "有限支持内允许潜在值或可见文本重复。三个适配器种子共享同一公开基座，置信区间没有将种子或词表轮换计为新题。"
            "六套措辞由本研究编写并在评分前固定，区间不能外推到任意英文措辞或其他模型总体。"
            "三个条件使用各自在上一轮训练的适配器，条件之间的差包含训练提示和推理提示两方面的影响。对于给定模型和条件，从旧面板切换到新面板时权重固定。规则前缀同时改变语义、长度与位置。本轮没有重新训练或重测梯度。"
        ),
        "",
        "[固定方案](PROTOCOL.md) · [六组措辞示例](WORDINGS.md) · [逐措辞与领域](by-wording-domain.csv) · [机器可读汇总](summary.json)",
        "",
        "从 core/ 目录执行以下命令。",
        "",
        "```sh",
        "../.venv/bin/python -B -m mask_conflict.template_width_run",
        "../.venv/bin/python -B -m mask_conflict.template_width_verify",
        "../.venv/bin/python -B -m mask_conflict.template_width_report",
        "```",
        "",
    ]
    if (out / "verification.json").exists():
        audit = json.loads((out / "verification.json").read_text())
        overlap = audit["data"]["old_surface_overlap_with_v1_512"]
        pos = lines.index("## 范围与复算") + 2
        lines[pos:pos] = [
            (
                f"独立核对了 {audit['data']['heldout_name_pairs']} 个持出名对与训练名对互不重叠。"
                f"新六组的 24 种输入字符串模板未出现在历史模板库。旧措辞面板的 {overlap['A']} 条 A、"
                f"{overlap['B']} 条 B 与 v1 的 512 条题有相同题面；{overlap['pair']} 条两视图都与同一旧题匹配。"
                "对每个模型、条件、措辞重算指定样本的 CPU 全词表预测，未加 padding。"
            ),
            " · ".join(
                f"{m}：{v['cpu_vectors']} 组预测，最大绝对对数概率差 {v['max_abs_log_probability_error']:.2g}"
                for m, v in audit["models"].items()
            )
            + "。",
            "",
        ]
    plot_rules(report, res, cells)
    outcomes = []
    for m, obj in res.items():
        a, b = (obj["panels"][p]["contrasts"]["rules-minimal"] for p in PANELS)
        effect = [
            x["mean"]
            for x in cells
            if x["model"] == m
            and x["panel"] == "new"
            and x["domain"] == -1
            and x["contrast"] == "rules-minimal"
        ]
        outcomes.append(
            f"- **{m}**：增加规则使来源反应在旧措辞上改变 {ic(a)}，新措辞合并后改变 {ic(b)}。"
            f"六个新措辞点估计范围为 {min(effect):+.3f} 至 {max(effect):+.3f}，其中 {sum(v > 0 for v in effect)}/6 为正。"
        )
    all_c = [
        c
        for obj in res.values()
        for panel in obj["panels"].values()
        for c in panel["contrasts"].values()
    ]
    widths = [(c["hi"] - c["lo"]) / 2 for c in all_c]
    stages = [
        x for obj in res.values() for p in obj["panels"].values() for x in p["conditions"].values()
    ]
    gates = sum(
        x["both_correct"]["mean"] >= 0.70 and x["both_correct"]["lo"] > 0.50 for x in stages
    )
    outcomes.append(
        f"- 预定的区间半宽目标 0.025 在 {sum(v <= 0.025 for v in widths)}/{len(widths)} 项比较中达到。"
        f"两个面板的全部 {len(stages)} 个模型与条件组合中，有 {gates} 个通过报告提取门槛，"
        f"有 {sum(x['near_blind'] for x in stages)} 个满足双视图接近解析盲解的标准。"
    )
    outcomes.append(
        "- 独立抽样的底层记录提高了当前措辞的统计精度。逐措辞差异和提取能力需要另行核对，"
        "不能从单个总体均值推断模型内部的来源识别机制。"
    )
    lines[2:2] = [
        "## 结论",
        "",
        *outcomes,
        "",
        "![两种模型逐措辞的来源反应及区间](rule-effects.png)",
        "",
    ]
    (report / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--report", type=Path, default=REPORT)
    args = ap.parse_args()
    write_report(args.out, args.report)
