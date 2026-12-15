"""Paired checkpoint contrasts by answer interface, with paired entity intervals."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .presentation import main as matched_presentation
from .common import ROOT, OUT, REPORT, read


def main():
    matched_presentation()
    matched = read(OUT / "matched-layout.json")
    panels = (("situated", "SituatedQA"), ("templama", "TempLAMA"))
    generated = read(OUT / "generation-analysis.json")["panels"]
    figure, axes = plt.subplots(
        1, 2, figsize=(7.05, 2.6), sharex=True, sharey=True, layout="constrained"
    )
    shown = []
    for ax, (p, label) in zip(axes, panels, strict=True):
        data = read(ROOT / "results/temporal-confirm" / p / "analysis.json")
        metrics = [
            data["decisions"]["native_answer"]["both_pair"],
            matched[p]["matched_letter_advantage"],
            generated[p]["base_minus_11"]["both_exact_pair"],
        ]
        for y, r in zip((2, 1, 0), metrics, strict=True):
            mean = 100 * r["mean"]
            lo, hi = [100 * x for x in r["ci95"]]
            color = "#126782" if y else "#a54727"
            ax.errorbar(
                mean,
                y,
                xerr=[[mean - lo], [hi - mean]],
                fmt="o",
                markersize=6,
                color=color,
                lw=1.6,
                capsize=3,
            )
            shown.append((lo, hi))
            ax.annotate(
                f"{mean:+.1f}",
                (mean, y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        ax.set_title(label, fontsize=10)
        ax.axvline(0, ls="--", lw=0.8, color=".5")
        ax.set_yticks(
            [0, 1, 2], ["Generated answer", "A/B, one layout", "A/B, four layouts"]
        )
        ax.set_ylim(-0.45, 2.55)
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    lo = min(-5, min(x[0] for x in shown) - 3)
    hi = max(5, max(x[1] for x in shown) + 3)
    axes[0].set_xlim(lo, hi)
    figure.supxlabel(
        "Paired accuracy difference, base minus seed 11 (percentage points)", fontsize=9
    )
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        figure.savefig(
            REPORT / "checkpoint-choice.pdf", metadata={"CreationDate": None}
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
