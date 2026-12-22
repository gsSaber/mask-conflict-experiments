"""Role-marker removal in the exact four-class experiment, with a length control."""

import argparse
import copy
import csv
from pathlib import Path
from statistics import mean, stdev

import torch

from .data import EVIDENCE, NUISANCE, Population, View
from .experiment import train
from .model import TinyDenoiser
from .position import RotaryToy

SEEDS = (11, 22, 33, 44, 55)
POSITIONS = ("abs002", "rope")
MARKERS = ("distinct", "removed", "shared")
STEPS = 600


def marker_view(view: View, markers: str) -> View:
    """Keep each view's original probability mass and Bayes reference for scoring."""
    # 标记消融只改变输入，保留原视图的权重和评分依据。
    x = view.x
    if markers == "removed":
        # Drop the two role tokens. No placeholder or gap in the position indices.
        keep = (x != EVIDENCE) & (x != NUISANCE)
        x = x[keep].reshape(len(x), x.shape[1] - 2)
    # 把两个标记替换成同一个符号，保留原长度，以排除删除标记导致的长度变化。
    elif markers == "shared":
        # Reuse one randomly initialized ID for both roles at the original length.
        x = x.masked_fill(x == NUISANCE, EVIDENCE)
    elif markers != "distinct":
        raise ValueError(markers)
    return View(x, view.posterior, view.weight)


def make_model(initial: TinyDenoiser, position: str, length: int):
    if position == "rope":
        # RotaryBlock slices the rotation tables to the actual input length.
        return RotaryToy(initial)
    if position != "abs002":
        raise ValueError(position)
    model = copy.deepcopy(initial)
    # Trim after initialization so the shorter input does not change the RNG
    # draws for the attention, feed-forward and output layers.
    if length != len(model.position):
        model.position = torch.nn.Parameter(model.position[:length].detach().clone())
    return model


def fit_all():
    population = Population()
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = TinyDenoiser()
        # 对同一个种子，六组实验使用相同的非位置参数初值，交叉比较两种位置编码和三种标记条件。
        for position in POSITIONS:
            for markers in MARKERS:
                views = {
                    v: marker_view(view, markers) for v, view in population.views.items()
                }
                model = make_model(initial, position, views["A"].x.shape[1])
                fit = train(
                    model,
                    population,
                    views,
                    STEPS,
                    0.002,
                    "cpu",
                    estimator="exact",
                    cosine=True,
                    label=f"{position}/{markers}/{seed}",
                )
                scores = fit["snapshots"][str(STEPS)]["metrics"]
                yield {
                    "seed": seed,
                    "position": position,
                    "markers": markers,
                    "steps": STEPS,
                    "tokens": fit["tokens_per_sequence"],
                    "parameters": fit["parameters"],
                    "A_ce": scores["A"]["ce"],
                    "B_ce": scores["B"]["ce"],
                    "A_excess": scores["A"]["excess"],
                    "B_excess": scores["B"]["excess"],
                }


def summarize(path: Path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(SEEDS) * len(POSITIONS) * len(MARKERS):
        raise ValueError("Unexpected number of fits")
    for position in POSITIONS:
        for markers in MARKERS:
            cell = [
                row
                for row in rows
                if row["position"] == position and row["markers"] == markers
            ]
            if sorted(int(row["seed"]) for row in cell) != list(SEEDS):
                raise ValueError(f"Missing or duplicate fit for {position}/{markers}")
            for view in ("A", "B"):
                losses = [float(row[f"{view}_excess"]) for row in cell]
                print(
                    f"{position} {markers} {view}: {mean(losses):.6f} "
                    f"(seed SD {stdev(losses):.6f})"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="Fit all conditions into a new CSV")
    action.add_argument(
        "--summarize", type=Path, help="Read a saved CSV without training"
    )
    args = parser.parse_args()
    if args.out:
        torch.set_num_threads(1)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", newline="") as stream:
            rows = list(fit_all())
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    summarize(args.out or args.summarize)
