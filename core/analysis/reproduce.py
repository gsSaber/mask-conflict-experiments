"""Rebuild the three main-text tables and the original two-panel figure."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = ("11", "22", "33", "44", "55")
ADAPTER_SEEDS = SEEDS[:3]
METHODS = ("paired", "independent", "pcgrad", "role")
MODELS = ("mdlm", "diffugpt")


def interval(values, seed, draws=10000):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    sample = rng.integers(len(values), size=(draws, len(values)))
    return np.quantile(values[sample].mean(axis=1), [0.025, 0.975])


def write_table(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def tables(data, out):
    rows = []
    # 姓名匹配任务中，role 与 sham 分别是来源和顺序标签。两边的准确率与超额损失应分别按种子汇总。
    for stage in (
        "informative",
        "null",
        "shared",
        "sham",
        "role",
        "only_A",
        "only_B",
        "long",
    ):
        row = [stage]
        for metric in ("excess", "hard_accuracy"):
            for view in "AB":
                value = mean(
                    data["source_matching"][s][stage][view][metric] for s in SEEDS
                )
                row.append(
                    f"{value:.4f}" if metric == "excess" else f"{100 * value:.2f}"
                )
        rows.append(row)
    write_table(
        out / "table1-source-matching.csv",
        ["stage", "A_excess", "B_excess", "A_accuracy_pct", "B_accuracy_pct"],
        rows,
    )
    rows = []
    for state in ("base", *ADAPTER_SEEDS):
        # 将全词表、候选间选择和合法答案集合的梯度分别比较。A 与 C 都保留证据。
        pairs = data["geometry"][state]["pairs"]
        rows.append(
            [
                state,
                *[f"{pairs['AB']['cosine'][k]:.4f}" for k in ("full", "choice", "set")],
                f"{pairs['AC']['cosine']['choice']:.4f}",
            ]
        )
    write_table(
        out / "table2-gradient-cosines.csv",
        ["checkpoint", "AB_full", "AB_choice", "AB_set", "AC_choice"],
        rows,
    )
    rows = []
    for style in ("0", "1"):
        acc = data["confirmation"]
        row = [int(style) + 1]
        for view in ("A", "B"):
            base = np.asarray(acc["base"][style][view]["candidate_accuracy"])
            final = np.mean(
                [acc[s][style][view]["candidate_accuracy"] for s in ADAPTER_SEEDS],
                axis=0,
            )
            if view == "A":
                # 每题先对三个微调版本取均值，再与基础版作差。以题目为抽样单位。
                change = (final - base) * 100
                bounds = interval(change, 62480)
            row.extend([f"{100 * base.mean():.2f}", f"{100 * final.mean():.2f}"])
        rows.append([*row, f"{change.mean():.2f}", *[f"{x:.2f}" for x in bounds]])
    write_table(
        out / "table3-confirmation.csv",
        [
            "wording",
            "A_base_pct",
            "A_final_pct",
            "B_base_pct",
            "B_final_pct",
            "A_delta_pp",
            "lower95_pp",
            "upper95_pp",
        ],
        rows,
    )


def write_diagnostics(data, out):
    rows = []
    for state, effects in data["choice_transfer"].items():
        for effect in effects:
            own = effect["source"]
            if own == "joint":
                continue
            other = "B" if own == "A" else "A"
            for style in ("0", "1"):
                step = effect["descent"][style]
                central = effect["central_choice_ce"][style]
                intervals = [
                    step[own]["candidate_ce"],
                    step[other]["candidate_ce"],
                    central[own],
                    central[other],
                ]
                bounds = [
                    summary["ci95"][i]
                    for summary, i in zip(intervals, (1, 0, 1, 0), strict=True)
                ]
                passed = bounds[0] < 0 < bounds[1] and bounds[2] < 0 < bounds[3]
                rows.append(
                    [state, effect["radius"], own, int(style) + 1, *bounds, passed]
                )
    write_table(
        out / "choice-transfer-stability.csv",
        [
            "state",
            "radius",
            "source",
            "wording",
            "own_upper",
            "cross_lower",
            "central_own_upper",
            "central_cross_lower",
            "meets_criterion",
        ],
        rows,
    )
    stability = {}
    for radius in (0.02, 0.002):
        stability[radius] = {}
        for direction in "AB":
            cells = [
                r[-1]
                for r in rows
                if r[0] in ADAPTER_SEEDS and r[1:3] == [radius, direction]
            ]
            assert len(cells) == len(ADAPTER_SEEDS) * 2
            stability[radius][direction] = all(cells)
    confirm = data["confirmation"]
    change = (
        np.mean([confirm[s]["1"]["A"]["candidate_ce"] for s in ADAPTER_SEEDS], axis=0)
        - confirm["base"]["1"]["A"]["candidate_ce"]
    )
    diagnostics = {
        "screening": data["screening"],
        "validation_denoising": {
            step: float(
                np.mean([run["steps"][step] for run in data["denoising"].values()])
            )
            for step in ("0", "400")
        },
        "validation_selected_steps": {
            s: run["best_step"] for s, run in data["denoising"].items()
        },
        "confirmation_wording_2_A_choice_ce_change": {
            "mean": float(np.mean(change)),
            "ci95": interval(change, 62480).tolist(),
        },
        "choice_stable_harm_across_endpoints_and_wordings": stability,
    }
    (out / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")


def figure(data, out):
    """Recreate Figure 1 from five independent seeds and paired passage-level changes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8), layout="constrained")
    colors = ("#007784", "#ae4c30")
    for i, v in enumerate("AB"):
        dx = (2 * i - 1) * 0.12
        for k, method in enumerate(METHODS):
            ys = [data["optimizer"][s][method][v] for s in SEEDS]
            ax1.scatter(
                np.full(5, k + dx),
                ys,
                alpha=0.7,
                s=25,
                color=colors[i],
                label=v if k == 0 else None,
            )
            ax1.hlines(
                mean(ys), k + dx - 0.085, k + dx + 0.085, color=colors[i], linewidth=2
            )
    ax1.set(
        yscale="log",
        ylabel="Held-out excess CE (nats)",
        xticks=list(range(4)),
        xticklabels=["Paired", "Repaired", "PCGrad", "Source tag"],
        title="(a) Hard-label training controls",
    )
    ax1.legend(frameon=False)
    for k, model in enumerate(MODELS):
        for i, v in enumerate("AB"):
            records = [
                data["copy_loss_changes"][model][source][v]
                for source in ("A", "B", "joint")
            ]
            ys = np.array([np.mean(x) for x in records]) * 1000
            lim = np.array([interval(x, 86327) for x in records]) * 1000
            ax2.errorbar(
                np.arange(3) + (k * 2 + i - 1.5) * 0.16,
                ys,
                yerr=[ys - lim[:, 0], lim[:, 1] - ys],
                fmt="o",
                color=colors[i],
                markerfacecolor=colors[i] if k == 0 else "white",
                capsize=2,
                markersize=5,
                label=f"{model} {v}",
            )
    ax2.axhline(0, c=".4", lw=0.75)
    ax2.set(
        ylabel="Test ΔCE (millinats)",
        xticks=np.arange(3),
        xticklabels=["A step", "B step", "Joint step"],
        title="(b) Natural copy cloze: native weights",
    )
    ax2.legend(frameon=False, ncol=2, fontsize=8)
    fig.savefig(out / "controls.png", dpi=240)
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(out / "controls.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--evidence", type=Path, default=Path("evidence/measurements.json.gz")
    )
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.evidence, "rt") as stream:
        data = json.load(stream)
    tables(data, args.out)
    for table, conditions in data["appendix_records"].items():
        columns = list(next(iter(conditions.values()))[0])
        rows = []
        for label, seeds in conditions.items():
            rows.append(
                [
                    label,
                    *[
                        mean(sample[k] for sample in seeds)
                        if seeds[0][k] is not None
                        else ""
                        for k in columns
                    ],
                ]
            )
        write_table(args.out / f"appendix-{table}.csv", ["condition", *columns], rows)
    write_diagnostics(data, args.out)
    figure(data, args.out)
    print(f"Wrote Figure 1, Tables 1–3 and the appendix tables to {args.out}")


if __name__ == "__main__":
    main()
