"""Aggregate matched template continuations across seeds, label shifts and latent records."""

import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

MODELS = ("mdlm", "diffugpt")
ARMS = ("legacy", "minimal", "rules")
SEEDS = (11, 22, 33)
STAGES = ("base", "step160", "joint", "only_A", "only_B")
PROBE_RADII = (0.05, 0.2)
FIELDS = (
    "kl_a",
    "kl_b",
    "blind_kl_a",
    "blind_kl_b",
    "role_tv",
    "role_logodds",
    "accuracy_a",
    "accuracy_b",
)
EXTRACTION = ("both_correct", "accuracy", "query_logodds")
ARM_NAMES = {"legacy": "原模板", "minimal": "明确真值", "rules": "明确真值与渠道规则"}


def read(path):
    return json.loads(path.read_text())


def latent_metrics(metrics, shifts):
    """Collapse all variants of each stimulus together, preserving its positioning in pairs."""
    ids = tuple(metrics["id"])
    n, remainder = divmod(len(ids), shifts)
    if not n or remainder:
        raise ValueError(f"{len(ids)} rows cannot form a panel of {shifts} label permutations")
    if len(set(ids[:n])) != n or any(ids[i : i + n] != ids[:n] for i in range(n, len(ids), n)):
        raise ValueError("Each label block must contain the same ordered unique latent record IDs")
    discordant = np.asarray(metrics["discordant"], dtype=bool).reshape(shifts, n)
    if not np.all(discordant == discordant[:1]):
        raise ValueError("The S!=E partition changed across label permutations")
    for field in ("template", "domain"):
        metadata = np.asarray(metrics[field]).reshape(shifts, n)
        if not np.all(metadata == metadata[:1]):
            raise ValueError(f"{field} changed across label permutations")
    arrays = {}
    for field in FIELDS:
        values = np.asarray(metrics[field], dtype=np.float64).reshape(shifts, n)
        if field == "role_logodds":
            if not np.all(np.isfinite(values) == discordant):
                raise ValueError("Signed role scores must be present exactly on the S!=E rows")
        elif not np.isfinite(values).all():
            raise ValueError(f"Nonfinite scores for {field}")
        arrays[field] = values.mean(axis=0)
    return ids, arrays


def metrics_for_stage(stage, shifts, reference):
    ids, scores = latent_metrics(stage["inference"], shifts)
    if reference.setdefault("inference", ids) != ids:
        raise ValueError("Inference record alignment differs between matched conditions")
    if "extraction" in stage:
        extraction = stage["extraction"]
        extraction_ids = tuple(extraction["id"])
        if reference.setdefault("extraction", extraction_ids) != extraction_ids:
            raise ValueError("Extraction record alignment differs between matched conditions")
        if len(set(extraction_ids)) != len(extraction_ids):
            raise ValueError("Duplicate extraction record IDs")
        for key in EXTRACTION:
            values = np.asarray(extraction[key], dtype=float)
            if values.shape != (len(extraction_ids),) or not np.isfinite(values).all():
                raise ValueError(f"Invalid extraction values for {key}")
            scores[key] = values
    return scores


def seed_average(stages):
    return {key: np.mean([s[key] for s in stages], axis=0) for key in stages[0]}


def interval(values):
    """Percentile bootstrap conditional on these fixed model/adapter states."""
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("No eligible records")
    rng = np.random.default_rng(524931)
    means = np.empty(5000)
    for i in range(0, len(means), 250):
        means[i : i + 250] = rng.choice(values, (250, len(values))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(values.mean()), "lo": float(low), "hi": float(high), "n": len(values)}


def stage_summary(arrays):
    result = {key: float(np.nanmean(values)) for key, values in arrays.items()}
    result["role_interval"] = interval(arrays["role_logodds"])
    result["near_blind"] = max(result["blind_kl_a"], result["blind_kl_b"]) < 0.02
    if "both_correct" in arrays:
        result["extraction_interval"] = interval(arrays["both_correct"])
        result["extraction_gate"] = (
            result["both_correct"] >= 0.70 and result["extraction_interval"]["lo"] > 0.50
        )
    return result


def probe_passes(probe):
    """Both task gradients must help their own view and harm the other, at a given radius."""
    updates = {(r["source"], r["radius"]): r for r in probe["updates"]}
    result = {}
    for radius in PROBE_RADII:
        directions = {}
        for own, other in (("A", "B"), ("B", "A")):
            row = updates[own, radius]
            directions[own] = all(
                row[method][own] < 0 < row[method][other] for method in ("descent", "center")
            )
        result[str(radius)] = {**directions, "both": all(directions.values())}
    return result


def load_cell(path):
    """Read a fresh training run or the compact CPU score archive."""
    if (path / "scores.npz").exists():
        from .template_archive import unpack

        return unpack(path)
    base = read(path / "base.json")
    records = {s: read(path / f"{s}.json") for s in SEEDS}
    cross = read(path / "cross.json") if (path / "cross.json").exists() else None
    return base, records, cross


def analyze(out, shifts):
    all_results = {}
    audit_path = out / "data-verification.json"
    audit = read(audit_path)["models"] if audit_path.exists() else {}
    for model in MODELS:
        reference, summaries, paired_inputs, crosses = {}, {}, {}, {}
        for arm in ARMS:
            path = out / model / arm
            baseline, records, cross = load_cell(path)
            base = metrics_for_stage(baseline, shifts, reference)
            stages = {stage: [] for stage in STAGES[1:]}
            probe, token_cost = {}, {}
            for seed in SEEDS:
                record = records[seed]
                stages["step160"].append(metrics_for_stage(record["step160"], shifts, reference))
                for branch in ("joint", "only_A", "only_B"):
                    stages[branch].append(
                        metrics_for_stage(record["branches"][branch], shifts, reference)
                    )
                probe[str(seed)] = probe_passes(record["probe"])
                warm, joint = record["train"], record["branches"]["joint"]["train"]
                token_cost[str(seed)] = int(warm["input_tokens"]) + int(joint["input_tokens"])
                signatures = (
                    record["init_sha256"],
                    warm["schedule_sha256"],
                    joint["schedule_sha256"],
                )
                if reference.setdefault(("schedule", seed), signatures) != signatures:
                    raise ValueError(
                        "Matched arms differ in initialization or sampled training records"
                    )
                for branch in record["branches"].values():
                    if branch["train"]["schedule_sha256"] != joint["schedule_sha256"]:
                        raise ValueError("Single-view schedules differ from the joint continuation")
            averages = {stage: seed_average(seeds) for stage, seeds in stages.items()}
            stages_out = {
                stage: stage_summary(scores) for stage, scores in {"base": base, **averages}.items()
            }
            summaries[arm] = {"stages": stages_out, "probe": probe, "joint_tokens": token_cost}
            paired_inputs[arm] = averages["joint"]
            if cross is not None:
                cells = {}
                for train_arm in ARMS:
                    if all(train_arm not in cross[str(s)] for s in SEEDS):
                        continue
                    seeds = [
                        metrics_for_stage(
                            {"inference": cross[str(s)][train_arm]}, shifts, reference
                        )
                        for s in SEEDS
                    ]
                    cross_avg = seed_average(seeds)
                    if train_arm == arm:
                        for key in FIELDS:
                            if not np.array_equal(
                                averages["joint"][key], cross_avg[key], equal_nan=True
                            ):
                                raise ValueError(
                                    "Cross-evaluation diagonal differs from the primary endpoint"
                                )
                    cells[train_arm] = stage_summary(cross_avg)
                crosses[arm] = cells
        contrasts = {}
        for old, new in itertools.pairwise(ARMS):
            a, b = paired_inputs[old], paired_inputs[new]
            contrasts[f"{new}-{old}"] = {
                k: interval(b[k] - a[k]) for k in ("role_logodds", "kl_a", "kl_b", "both_correct")
            }
        with gzip.open(out / model / "legacy" / "data.json.gz", "rt") as f:
            extraction_rows = json.load(f)["extraction"]
        unique_pairs = len({tuple(tuple(query) for query in row["x"]) for row in extraction_rows})
        overlap = audit.get(model, {}).get("fresh_base_overlap_with_historical_test")
        all_results[model] = {
            "historical_overlap": overlap,
            "unique_extraction_pairs": unique_pairs,
            "conditions": summaries,
            "contrasts": contrasts,
            "cross": crosses,
            "latent_n": len(reference["inference"]) // shifts,
            "extraction_n": len(reference["extraction"]),
        }
    return all_results


def pair(row, keys):
    return " / ".join(f"{row[k]:.3f}" for k in keys)


def ci(x):
    return f"{x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"


def report(results, shifts):
    lines = [
        "# 三种英文提示下的来源匹配实验",
        "",
        "三种条件为原英文模板、仅明确最终字段记录真值的模板、在相同正文上说明渠道规则的模板。评估比较同一潜在记录和同一组适配器种子。主分析使用第 260 步联合适配终点。",
        "",
        "## 角色姓名交换与四选一预测",
        "",
        "A 保留指定报告，B 保留独立报告。超额损失是正确后验到模型的 KL，盲预测 KL 是固定混合可靠性 0.60 的后验到模型的 KL，单位均为 nat。两项盲预测 KL 的均值均小于 0.02 才记为接近，此阈值仅作操作性判据。来源反应只在初估与可见指定报告冲突的记录上计算。固定可见值、报告位置和掩码，仅交换指定者姓名，计算模型对可见值相对初估值的对数几率变化。正确后验给出 ln(57) ≈ 4.043，完全忽略姓名给出 0。",
        "",
        "| 模型 | 条件 | 阶段 | 超额损失 A / B | 盲预测 KL A / B | 接近盲解 | 来源反应 | 换姓名 TV |",
        "|---|---|---|---:|---:|---|---:|---:|",
    ]
    for model, data in results.items():
        for arm, experiments in data["conditions"].items():
            for stage, label in (("base", "训练前"), ("joint", "联合 260 步")):
                x = experiments["stages"][stage]
                lines.append(
                    f"| {model} | {ARM_NAMES[arm]} | {label} | {pair(x, ('kl_a', 'kl_b'))} | "
                    f"{pair(x, ('blind_kl_a', 'blind_kl_b'))} | {'是' if x['near_blind'] else '否'} | "
                    f"{x['role_logodds']:.3f} | {x['role_tv']:.3f} |"
                )
    lines += [
        "",
        "## 主要配对差异",
        "",
        f"数值为后列条件减前列条件。每条记录内先平均三个适配器种子以及 {shifts} 个循环标签映射，随后对潜在记录配对重采样 5,000 次。来源反应只重采样冲突记录。方括号给出条件于这些种子的 95% 百分位区间，未作多重比较校正。负的超额损失差表示误差减少。",
        "",
        "| 模型 | 条件变化 | 来源反应差 | A 超额损失差 | B 超额损失差 | 双查询均正确率差 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model, data in results.items():
        for old, new in itertools.pairwise(ARMS):
            x = data["contrasts"][f"{new}-{old}"]
            lines.append(
                f"| {model} | {ARM_NAMES[old]} → {ARM_NAMES[new]} | "
                + " | ".join(ci(x[k]) for k in ("role_logodds", "kl_a", "kl_b", "both_correct"))
                + " |"
            )
    lines += [
        "",
        "## 报告提取能力",
        "",
        "两份报告都可见，且报告值不同。每条记录依次查询两个名字，同一对中的两次回答都正确才计 1。通过能力门槛要求平均配对正确率至少 0.70，且按记录重采样的 95% 区间下端高于 0.50。提取正确率的种子平均先在记录内计算。",
        "",
        "| 模型 | 条件 | 原始配对正确率 | 联合 260 步配对正确率与区间 | 联合终点通过门槛 |",
        "|---|---|---:|---:|---|",
    ]
    for model, data in results.items():
        for arm, experiments in data["conditions"].items():
            stages = experiments["stages"]
            x = stages["joint"]
            lines.append(
                f"| {model} | {ARM_NAMES[arm]} | {stages['base']['both_correct']:.3f} | "
                f"{ci(x['extraction_interval'])} | {'是' if x['extraction_gate'] else '否'} |"
            )
    lines += [
        "",
        "## 单视图续训和局部交叉更新",
        "",
        "三个续训分支均从同条件的第 160 步共享模型继续 100 步。在第 160 步，独立 probe 给出单视图更新方向；到持出集测量每个方向对 A、B 的超额损失变化。更新评估使用原始类别词映射，四种循环映射用于预测指标。表中计数按半径分别计算：A 和 B 两个更新方向都须使自身损失下降、另一个视图上升，并同时符合实际下降步和正反扰动中心差的符号。",
        "",
        "| 模型 | 条件 | 160 步 A / B | 仅 A 终点 A / B | 仅 B 终点 A / B | 双向互害种子数 / 3（0.05 / 0.20） |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model, data in results.items():
        for arm, experiments in data["conditions"].items():
            stages = experiments["stages"]
            counts = [
                sum(p[str(r)]["both"] for p in experiments["probe"].values()) for r in PROBE_RADII
            ]
            lines.append(
                f"| {model} | {ARM_NAMES[arm]} | "
                + " | ".join(
                    pair(stages[s], ("kl_a", "kl_b")) for s in ("step160", "only_A", "only_B")
                )
                + f" | {counts[0]} / {counts[1]} |"
            )
    if any(data["cross"] for data in results.values()):
        lines += [
            "",
            "## 更换评估提示的次级比较",
            "",
            "固定联合训练终点，只改变评估提示。每格报告种子平均结果。",
            "",
            "| 模型 | 训练提示 | 评估提示 | 超额损失 A / B | 来源反应 |",
            "|---|---|---|---:|---:|",
        ]
        for model, data in results.items():
            for test, cells in data["cross"].items():
                for train, x in cells.items():
                    lines.append(
                        f"| {model} | {ARM_NAMES[train]} | {ARM_NAMES[test]} | "
                        f"{pair(x, ('kl_a', 'kl_b'))} | {x['role_logodds']:.3f} |"
                    )
    lines += ["", "## 样本与证据边界", ""]
    for model, data in results.items():
        n = data["conditions"]["legacy"]["stages"]["joint"]["role_interval"]["n"]
        lines.append(
            f"- {model}：{data['latent_n']} 个潜在测试记录，{n} 个初估与指定报告冲突的记录，{data['extraction_n']} 个抽样提取对，对应 {data['unique_extraction_pairs']} 对不同的输入序列。提取区间按抽样记录计算。"
        )
        overlap = data["historical_overlap"]
        if overlap is not None:
            lines.append(
                f"  新随机流抽样的原模板记录与旧 384 条测试记录按可见输入核对，"
                f"A 有 {overlap['A_context']} 条重复，B 有 {overlap['B_context']} 条重复，"
                f"其中 {overlap['both_contexts_same_historical_record']} 条的两个视图均与同一旧记录相同。"
            )
        tokens = {
            ARM_NAMES[arm]: round(np.mean(list(row["joint_tokens"].values())))
            for arm, row in data["conditions"].items()
        }
        lines.append(
            f"  三种条件各自从相同种子初始化，每个联合终点见到 4,160 对记录（8,320 条模型输入）。长度随模板变化，联合 260 步平均输入 token 数依次是{tokens['原模板']:,}、{tokens['明确真值']:,}、{tokens['明确真值与渠道规则']:,}。"
        )
    lines += [
        "",
        "只有完整规则条件给出了随机渠道的定性身份。明确真值与原模板的比较同时改变了措辞和记录字段；添加规则前缀还会改变序列长度与位置。这些对比衡量整个条件的效应。",
        "",
        "四候选预测对数几率和 KL 衡量当前读出接口。未通过提取门槛时，弱姓名反应仍可能来自读不出报告者。通过门槛本身也只支持该提取题型上的能力。接近零的点估计或包含零的差值区间不能证明统计等价。有限步长互害描述指定的状态和低秩参数空间。三个种子属于同一发布权重的适配器初始化。",
        "",
    ]
    highlights = ["", "## 第 260 步主要结果", ""]
    for model, data in results.items():
        values = data["contrasts"]
        past = values["minimal-legacy"]["role_logodds"]
        extra = values["rules-minimal"]["role_logodds"]
        gates = [
            ARM_NAMES[a]
            for a, v in data["conditions"].items()
            if v["stages"]["joint"]["extraction_gate"]
        ]
        blind = [
            ARM_NAMES[a]
            for a, v in data["conditions"].items()
            if v["stages"]["joint"]["near_blind"]
        ]
        highlights.append(
            f"- {model}：相对原模板，明确真值后的来源反应差为 {ci(past)}；"
            f"在同一正文上再加规则后的差为 {ci(extra)}。"
            f"通过提取门槛的条件：{'、'.join(gates) or '无'}。满足盲解 KL 阈值的条件：{'、'.join(blind) or '无'}。"
        )
        if extra["lo"] > 0:
            highlights.append("  加规则后的配对区间高于零，支持姓名反应在该模型与测试分布上增强。")
        elif extra["hi"] < 0:
            highlights.append("  加规则后的配对区间低于零，支持姓名反应在该模型与测试分布上减弱。")
        else:
            highlights.append("  加规则后的配对区间包含零，数据未确定该差异的方向。")
        if not gates:
            highlights.append(
                "  三个终点的提取能力均未过门槛，单凭姓名反应无法将损失归因为特定来源盲机制。"
            )
    lines[3:3] = highlights
    lines += [
        "## 复算",
        "",
        "从 core/ 目录执行以下命令，可从保存的逐记录概率和训练记录重建本报告及 summary.json，无需再训练。",
        "",
        "```sh",
        "../.venv/bin/python -m mask_conflict.template_controls_report --out results/template-controls-v1 --report reports/template-controls-v1",
        "```",
        "",
        "事前方案、数据核验及训练重放命令见 [PROTOCOL.md](PROTOCOL.md)。",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--shifts", type=int, default=4)
    args = parser.parse_args()
    results = analyze(args.out, args.shifts)
    args.report.mkdir(parents=True, exist_ok=True)
    (args.report / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (args.report / "RESULTS.md").write_text(report(results, args.shifts))


if __name__ == "__main__":
    main()
