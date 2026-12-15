"""Rebuild the manuscript plots from archived scores and fitted models.

Run with the repository environment, from any directory. The original experiment
reports and their replay hashes are independent of the manuscript layout.
"""

import csv
import gzip
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from minimax import compute, enumerated_excess
from replay.replay import ARMS, PANELS, STATES, check, temporal

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
WIDTH = 452
BLUE, RUST = "#155B75", "#A44720"
INK, MID, LINE, BAND = "#192E3B", "#435C68", "#CFDADF", "#F0F5F7"
STYLES = [(BLUE, "o"), (RUST, "s")]
SEEDS = ("11", "22", "33", "44", "55")


def read(path):
    return json.loads(path.read_text())


def canvas(height):
    """Use physical points so labels keep their size across full-width panels."""
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    return fig


def panel(fig, x, y, width, height):
    h = fig.get_figheight() * 72
    ax = fig.add_axes([x / WIDTH, y / h, width / WIDTH, height / h])
    ax.tick_params(length=0, pad=3, colors=MID)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    return ax


def label(fig, x, y, text, *, size=8.5, color=INK, bold=False, align="left"):
    fig.text(
        x / WIDTH,
        y / (fig.get_figheight() * 72),
        text,
        ha=align,
        va="center",
        color=color,
        fontsize=size,
        weight="bold" if bold else "normal",
    )


def save(fig, name):
    # Catch cropped labels at the final physical size, including axis ticks.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text():
            bb = t.get_window_extent(renderer)
            if (
                bb.x0 < -0.5
                or bb.y0 < -0.5
                or bb.x1 > fig.bbox.x1 + 0.5
                or bb.y1 > fig.bbox.y1 + 0.5
            ):
                raise ValueError(f"Label outside {name}: {t.get_text()}")
    fig.savefig(PAPER / "figures" / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def estimate(ax, y, mean, interval, series, size=5.1):
    color, marker = STYLES[series]
    lo, hi = interval
    assert lo <= mean <= hi
    ax.hlines(y, lo, hi, color=color, lw=1.35, zorder=2)
    if hi - lo > 1e-8:
        ax.plot([lo, hi], [y, y], ls="", marker="|", ms=4.2, mew=0.85, color=color, zorder=2)
    ax.plot(
        mean, y, marker=marker, ms=size, mec="white", mew=0.55, color=color, zorder=3, clip_on=False
    )


def view_key(fig, x, y):
    for j, (color, marker) in enumerate(STYLES):
        pos = x + 46 * j
        fig.add_artist(
            mpl.lines.Line2D(
                [pos / WIDTH],
                [y / (fig.get_figheight() * 72)],
                transform=fig.transFigure,
                color=color,
                marker=marker,
                ms=4.5,
            )
        )
        label(fig, pos + 6, y, f"View {'AB'[j]}", color=color, bold=True, size=8.4)


def controls():
    with gzip.open(ROOT / "core/evidence/measurements.json.gz") as fh:
        data = json.load(fh)
    fig = canvas(159)
    label(fig, 0, 152, "(a)  Source matching", size=9.5, bold=True)
    label(fig, 207, 152, "(b)  Copy cloze", size=9.5, bold=True)
    view_key(fig, 360, 152)

    left = panel(fig, 56, 30, 134, 108)
    left.set_xscale("log")
    left.set_xticks([0.003, 0.01, 0.03, 0.10, 0.30], ["0.003", "0.01", "0.03", "0.1", "0.3"])
    left.set_xlim(0.002, 0.35)
    left.minorticks_off()
    left.set_ylim(3.5, -0.5)
    left.set_yticks(range(4), ["Paired", "Re-paired", "PCGrad", "Source tags"])
    left.grid(axis="x", color=LINE, linewidth=0.6)
    for i, method in enumerate(("paired", "independent", "pcgrad", "role")):
        if i % 2 == 0:
            left.axhspan(i - 0.5, i + 0.5, color=BAND, zorder=-1, lw=0)
        for j, (color, marker) in enumerate(STYLES):
            xs = [data["optimizer"][s][method]["AB"[j]] for s in SEEDS]
            y = i + (j - 0.5) * 0.43
            left.scatter(
                xs,
                y + np.linspace(-0.17, 0.17, 5),
                s=5,
                marker=marker,
                facecolor="white",
                edgecolor=color,
                linewidth=0.8,
                zorder=3,
            )
            left.vlines(np.mean(xs), y - 0.20, y + 0.20, color=color, lw=1.35, zorder=2)
    label(fig, 109, 7, "Excess CE (nats, log scale)", align="center", size=9)

    right = panel(fig, 300, 30, 147, 108)
    right.set_xlim(-17, 8)
    right.set_ylim(5.5, -0.5)
    right.set_xticks([-15, -10, -5, 0, 5])
    right.set_yticks(range(6), ["A step", "B step", "Joint"] * 2)
    right.axhspan(-0.5, 2.5, color=BAND, lw=0, zorder=-1)
    right.grid(axis="x", color=LINE, linewidth=0.6)
    right.axvline(0, color=MID, lw=1.05)
    # Reuse the same passage draws across steps, models and views, as in
    # core/analysis/reproduce.py. The directions are held fixed.
    idx = np.random.default_rng(86327).integers(384, size=(10000, 384))
    for k, (key, model) in enumerate([("mdlm", "MDLM"), ("diffugpt", "DiffuGPT-S")]):
        label(fig, 207, 111 - 54 * k, model, bold=True, size=8.4)
        for i, step in enumerate(("A", "B", "joint")):
            for j, view in enumerate("AB"):
                values = np.asarray(data["copy_loss_changes"][key][step][view])
                assert values.shape == (384,)
                ci = np.quantile(values[idx].mean(axis=1), [0.025, 0.975])
                estimate(right, 3 * k + i + (j - 0.5) * 0.36, 1000 * values.mean(), 1000 * ci, j)
    label(fig, 342, 7, "Change in CE (millinats)", size=9, align="center")
    save(fig, "controls.pdf")


def date_intervention():
    results, _ = temporal()
    expected = read(PAPER / "replay/expected.json")
    fig = canvas(158)
    label(fig, 0, 131, "Input", bold=True)
    titles = ["TempLAMA", "SituatedQA"]
    for k, (panel_id, n) in enumerate(PANELS.items()):
        x = 56 + 204 * k
        label(
            fig,
            x - 4,
            151,
            f"({'ab'[k]})  {titles[k]}  ·  {n} {'new' if k == 0 else 'prior'} subjects",
            size=9.5,
            bold=True,
        )
        label(fig, x + 54, 131, "Both dates correct", align="center", bold=True)
        ax = panel(fig, x, 19, 109, 102)
        ax.set_xlim(0, 1)
        ax.set_ylim(4.5, -0.5)
        ax.set_xticks(np.arange(5) / 4, [f"{i}%" for i in range(0, 101, 25)])
        ax.set_yticks([])
        ax.grid(axis="x", lw=0.65, color=LINE)
        for i in (0, 2, 4):
            ax.axhspan(
                i - 0.5, i + 0.5, xmin=-0.05, xmax=1.74, lw=0, color=BAND, clip_on=False, zorder=-1
            )
        for j, state in enumerate(STATES):
            key = f"{panel_id}/{state}"
            d = results[key]
            check(d, expected[key], key)
            col = x + 132 + 39 * j
            color, marker = STYLES[j]
            ax.plot(
                (col - 16 - 7 * j - x) / 109,
                -0.99,
                marker=marker,
                color=color,
                ms=3.9,
                clip_on=False,
            )
            label(
                fig,
                col,
                131,
                ("Base", "Seed 11")[j],
                align="center",
                color=color,
                bold=True,
                size=8.2,
            )
            for i, arm in enumerate(ARMS):
                count = d["both"][arm]
                estimate(ax, i + (j - 0.5) * 0.37, count / n, d["ci95"][arm], j)
                label(
                    fig,
                    col,
                    110.8 - 20.4 * i,
                    str(count),
                    align="center",
                    color=color,
                    size=9.2,
                    bold=True,
                )
    for i, name in enumerate(("Raw", "Position", "Date", "Reversed", "Filter")):
        label(fig, 0, 110.8 - 20.4 * i, name, size=8.9)
    save(fig, "source-intervention.pdf")


def mixture():
    data = read(ROOT / "source/results/mixture-prediction/summary.json")
    theory = compute()
    fig = canvas(166)
    label(fig, 0, 158, "(a)  Predicted and fitted losses", size=9.5, bold=True)
    label(fig, 234, 158, "(b)  Matched inputs", size=9.5, bold=True)
    view_key(fig, 360, 158)
    left = panel(fig, 44, 30, 176, 115)
    left.set_xlim(0.22, 0.78)
    left.set_ylim(0, 0.42)
    left.set_xticks([0.25, 0.50, 0.75], ["0.25", "0.50", "0.75"])
    left.set_yticks(np.arange(5) / 10)
    left.set_ylabel("Excess CE (nats)", labelpad=3)
    left.grid(axis="y", color=LINE, lw=0.6)
    weights = np.linspace(0.25, 0.75, 151)
    for j, (c, marker) in enumerate(STYLES):
        truth = theory["view_reliabilities"][j]
        risks = [enumerated_excess(truth, 0.25 + 0.7 * w, 0.75, 4) for w in weights]
        left.plot(weights, risks, color=c, lw=1.45, ls=["-", "--"][j])
        for w, env in zip((0.25, 0.5, 0.75), ("low", "reference", "high")):
            fits = [data["curve"][env][s]["AB"[j]] for s in SEEDS]
            prediction = enumerated_excess(truth, 0.25 + 0.7 * w, 0.75, 4)
            assert all(abs(cell["pooled_excess"] - prediction) < 1e-7 for cell in fits)
            left.scatter(
                w + np.linspace(-0.022, 0.022, 5),
                [f["excess"] for f in fits],
                marker=marker,
                s=14,
                facecolor="white",
                edgecolor=c,
                lw=0.85,
                zorder=3,
            )
    x = theory["least_favourable_A_weight"]
    y = theory["weighted_lower_bound_nats"]
    left.plot(x, y, marker="D", ms=5, mec="white", mew=0.5, color=INK, zorder=5)
    left.annotate(
        f"Equal risk at {x:.3f}\n{y:.5f} nats",
        xy=(x, y),
        xytext=(0.516, 0.385),
        ha="center",
        va="top",
        size=8.3,
        color=INK,
        linespacing=1.25,
        arrowprops={"arrowstyle": "-", "color": MID, "lw": 0.75, "shrinkB": 4},
    )
    label(fig, 132, 6, "Training weight on A", align="center", size=9)

    # Keep zero in the display. Exact means make the very small shifts readable.
    right = panel(fig, 293, 30, 103, 115)
    right.set_xlim(0, 0.31)
    right.set_xticks([0, 0.1, 0.2, 0.3], ["0", "0.1", "0.2", "0.3"])
    right.set_ylim(3.5, -0.5)
    right.tick_params(axis="y", pad=6)
    right.set_yticks(range(4), ["Shared", "Position tag", "Source tag", "True shift"])
    right.grid(axis="x", color=LINE, linewidth=0.6)
    right.axhspan(2.5, 3.5, color=BAND, lw=0, zorder=-1, xmin=-0.02, xmax=1.51, clip_on=False)
    for i, name in enumerate(("shared", "position", "semantic", None)):
        for j, (color, marker) in enumerate(STYLES):
            if name is None:
                value = data["oracle_separation"] if j == 0 else 0
            else:
                value = np.mean([data["seeds"][s]["TV"][name]["AB"[j]] for s in SEEDS])
            y = i + (j - 0.5) * 0.40
            right.hlines(y, 0, value, lw=1.2, color=color)
            right.plot(value, y, marker=marker, color=color, ms=4.8, clip_on=False)
            label(
                fig,
                449,
                145 - (y + 0.5) * 115 / 4,
                f"{value:.5f}",
                color=color,
                align="right",
                size=8.7,
            )
    label(fig, 350, 6, "Total variation distance", align="center", size=9)
    save(fig, "mixture.pdf")


def source_policy():
    """Contrast the pre-swap diagnostic with the gain on 192 held-out pairs."""
    with (ROOT / "source/reports/source-policy/summary.csv").open(newline="") as handle:
        rows = {(r["family"], int(r["warmup"]), r["policy"]): r for r in csv.DictReader(handle)}
    fig = canvas(166)
    for x, title in [
        (0, "Model"),
        (63, "Steps"),
        (100, "Sensitivity"),
        (165, "Single-record accuracy"),
        (307, "Gain (percentage points)"),
    ]:
        label(fig, x, 157, title, size=8.6, bold=True)

    read_ax = panel(fig, 168, 19, 92, 128)
    gain_ax = panel(fig, 316, 19, 105, 128)
    for ax in (read_ax, gain_ax):
        ax.set_ylim(8.5, -0.5)
        ax.set_yticks([])
        ax.grid(axis="x", color=LINE, lw=0.55)
        ax.tick_params(axis="x", labelsize=8.1)
    read_ax.set_xlim(48, 76)
    read_ax.set_xticks([50, 65, 75], ["50%", "65%", "75%"])
    read_ax.axvline(65, color=INK, lw=1, ls=(0, (3, 2)))
    gain_ax.patch.set_visible(False)  # Keep the model band across both panels.
    gain_ax.set_xlim(-5, 6.5)
    gain_ax.set_xticks([-4, -2, 0, 2, 4, 6])
    gain_ax.axvline(0, color=MID, lw=1.05)
    read_ax.axhspan(
        2.5,
        5.5,
        xmin=-168 / 92,
        xmax=(WIDTH - 168) / 92,
        clip_on=False,
        color=BAND,
        lw=0,
        zorder=-1,
    )
    for k, (key, name) in enumerate(
        [("mdlm", "MDLM"), ("diffugpt", "DiffuGPT-S"), ("qwen", "Qwen3-0.6B")]
    ):
        for j, steps in enumerate((0, 64, 192)):
            i = 3 * k + j
            row = rows[key, steps, "source"]
            control = max(
                float(rows[key, steps, branch]["paired_test_accuracy"])
                for branch in ("ordinary", "order")
            )
            gain = 100 * float(row["G"])
            assert abs(gain - 100 * (float(row["paired_test_accuracy"]) - control)) < 1e-8
            low, high = 100 * float(row["G_lower"]), 100 * float(row["G_upper"])
            reading = 100 * float(row["single_accuracy"])
            passed = reading >= 65
            y = 147 - (i + 0.5) * 128 / 9
            if j == 0:
                label(fig, 1, y, name, bold=True, size=8.3)
            label(fig, 86, y, str(steps), align="right")
            label(fig, 142, y, f"{float(row['S']):+.4f}".replace("-", "−"), align="right")
            read_ax.plot(
                reading, i, marker="o", ms=5, mfc=BLUE if passed else "white", mec=BLUE, mew=1.1
            )
            label(fig, 299, y, f"{reading:.2f}%", align="right", bold=passed, color=BLUE)
            estimate(gain_ax, i, gain, [low, high], 1, size=4.5)
            label(fig, 451, y, f"{gain:+.2f}".replace("-", "−"), align="right", color=RUST)
    save(fig, "source-policy.pdf")


def checkpoint_choice():
    folder = ROOT / "interfaces/results"
    matched = read(folder / "interface-transfer/matched-layout.json")
    generated = read(folder / "interface-transfer/generation-analysis.json")["panels"]
    fig = canvas(137)
    label(fig, 0, 129, "Records", bold=True)
    label(fig, 46, 129, "Answer format", bold=True)
    for i, name in enumerate(("A/B, four layouts", "A/B, fixed order", "Generated", "Generated")):
        label(fig, 0, 106 - 19 * i, "Both" if i < 3 else "One")
        label(fig, 46, 106 - 19 * i, name)
    for k, (key, title) in enumerate((("situated", "SituatedQA"), ("templama", "TempLAMA"))):
        x = 135 + 165 * k
        label(
            fig,
            x - 6,
            129,
            f"({'ab'[k]})  {title} · {29 if k == 0 else 48} subjects",
            size=9,
            bold=True,
        )
        data = read(folder / "temporal-confirm" / key / "analysis.json")
        scores = generated[key]["base_minus_11"]
        metrics = [
            data["decisions"]["native_answer"]["both_pair"],
            matched[key]["matched_letter_advantage"],
            scores["both_exact_pair"],
            scores["single_exact_pair"],
        ]
        ax = panel(fig, x, 39.5, 117, 76)
        ax.set_ylim(3.5, -0.5)
        ax.set_yticks([])
        ax.set_xlim(-52, 77)
        ax.set_xticks([-50, -25, 0, 25, 50, 75])
        ax.axhspan(2.5, 3.5, color=BAND, zorder=-1, lw=0, xmin=-0.03, xmax=1.29, clip_on=False)
        ax.grid(axis="x", color=LINE, linewidth=0.6)
        ax.axvline(0, lw=1.05, color=MID)
        for i, rec in enumerate(metrics):
            mean = rec["mean"] * 100
            j = int(i >= 2)
            estimate(ax, i, mean, np.asarray(rec["ci95"]) * 100, j, size=5.6)
            label(
                fig,
                x + 150,
                106 - 19 * i,
                f"{mean:+.1f}".replace("-", "−"),
                color=STYLES[j][0],
                align="right",
                bold=True,
            )
    label(
        fig,
        WIDTH / 2,
        8,
        "Two-date accuracy, Dream base minus seed 11 (percentage points)",
        size=9.4,
        align="center",
    )
    save(fig, "checkpoint-choice.pdf")


if __name__ == "__main__":
    (PAPER / "figures").mkdir(exist_ok=True)
    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "pdf.fonttype": 42,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.labelsize": 9,
        }
    ):
        controls()
        date_intervention()
        mixture()
        source_policy()
        checkpoint_choice()
