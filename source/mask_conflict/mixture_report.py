"""Render the prespecified finite-population prediction and identical-input test."""

import csv
import json
from statistics import mean
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import Population
from .mixture_prediction import CONDITIONS, ROOT, conditional_kl, exact_inputs


def main():
    data = json.loads((ROOT / "results/mixture-prediction/summary.json").read_text())
    out = ROOT / "reports/mixture-prediction"
    with (out / "seed-results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "seed",
                "environment",
                "A_weight",
                "A_reliability",
                "view",
                "predicted_excess",
                "measured_excess",
                "absolute_error",
            ]
        )
        for env, values in data["curve"].items():
            for seed, cells in values.items():
                for v in "AB":
                    cell = cells[v]
                    writer.writerow(
                        [
                            seed,
                            env,
                            *CONDITIONS[env],
                            v,
                            cell["pooled_excess"],
                            cell["excess"],
                            abs(cell["excess"] - cell["pooled_excess"]),
                        ]
                    )
    with (out / "distances.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "branch", "A_distance", "B_distance", "seed_pass"])
        for seed, r in data["seeds"].items():
            for branch in ("shared", "position", "semantic"):
                writer.writerow(
                    [
                        seed,
                        branch,
                        r["TV"][branch]["A"],
                        r["TV"][branch]["B"],
                        r["pass"],
                    ]
                )
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    w = [0.25, 0.5, 0.75]
    population = Population(0.95)
    weights = [0.25 + i / 200 for i in range(101)]
    theory = {"A": [], "B": []}
    for weight in weights:
        for view, (_, truth, blind, context_weights) in exact_inputs(
            population, weight, 0.95
        ).items():
            theory[view].append(conditional_kl(truth, blind, context_weights))
    for view, color, marker in [("A", "#126782", "o"), ("B", "#a54727", "s")]:
        fields = [data["curve"][c] for c in ("low", "reference", "high")]
        left.plot(
            weights, theory[view], color=color, lw=1.8, label=f"View {view}, prediction"
        )
        for weight, seeds in zip(w, fields, strict=True):
            offsets = [-0.010, -0.005, 0, 0.005, 0.010]
            left.scatter(
                [weight + a for a in offsets],
                [c[view]["excess"] for c in seeds.values()],
                s=20,
                marker=marker,
                facecolors="white",
                edgecolors=color,
                zorder=3,
            )
    left.scatter(
        [],
        [],
        facecolors="white",
        edgecolors=".3",
        s=20,
        label="Fitted models (5 seeds)",
    )
    left.legend(frameon=False, fontsize=8)
    left.set(
        xlabel="Weight on view A",
        ylabel="Population excess CE (nats)",
        xticks=w,
        title="Population risk at 600 steps",
    )
    for i, b in enumerate(("shared", "position", "semantic")):
        for j, (view, color) in enumerate([("A", "#126782"), ("B", "#a54727")]):
            y = [v["TV"][b][view] for v in data["seeds"].values()]
            x = i + (0.12 if j else -0.12)
            right.scatter(
                [x + a for a in (-0.03, -0.015, 0, 0.015, 0.03)],
                y,
                s=18,
                color=color,
                alpha=0.8,
                label=f"View {view}" if i == 0 else None,
            )
            right.hlines(mean(y), x - 0.085, x + 0.085, color=color)
    right.axhline(
        data["oracle_separation"],
        ls="--",
        color=".45",
        lw=1,
        label="Role-aware oracle (A)",
    )
    right.set(
        xticks=[0, 1, 2],
        xticklabels=["Shared", "Position tag", "Source tag"],
        ylabel="Mean total variation",
        title="Same inputs, pooled reliability 0.60",
    )
    right.legend(frameon=False, fontsize=8, loc="center left")
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(out / "predictions.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
