"""Reproduce the fixed 600-step training check at the population minimax weight."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

import torch

from minimax import compute

HERE = Path(__file__).resolve().parent
CODE = HERE / "equalizer_code"
sys.path.insert(0, str(CODE))

from mask_conflict.data import Population
from mask_conflict.mixture_prediction import SEEDS, atomic_save, exact_inputs, measure, train


def fingerprint():
    sources = [
        HERE / "equalizer-protocol.md", Path(__file__), HERE / "minimax.py",
        *sorted((CODE / "mask_conflict").glob("*.py")),
    ]
    return {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def run(directory):
    directory.mkdir(parents=True, exist_ok=True)
    theory = compute()
    weight = theory["least_favourable_A_weight"]
    reference = theory["attainable_upper_bound_nats"]
    names = ("shared", "position", "semantic")
    inputs = {"torch": str(torch.__version__), "threads": torch.get_num_threads(),
              "device": "cpu", "weight_A": weight, "source_sha256": fingerprint()}
    protocol_path = directory / "locked-inputs.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != inputs:
            raise ValueError("Environment or source differs from the locked run")
    else:
        atomic_save(protocol_path, inputs)

    population = Population(evidence_reliability=.95)
    records = exact_inputs(population, weight, .95)
    rows = []
    for seed in SEEDS:
        for branch in names:
            path = directory / f"seed-{seed}-{branch}.json"
            if path.exists():
                archived = json.loads(path.read_text())
                assert archived["seed"] == seed and archived["branch"] == branch
                metrics = archived["views"]
            else:
                model = train(population, weight, branch, seed)
                assert next(model.parameters()).device.type == "cpu"
                metrics = measure(model, records)
                atomic_save(path, {"seed": seed, "branch": branch, "views": metrics})
            a, b = (metrics[view]["excess"] for view in "AB")
            row = {"seed": seed, "branch": branch, "A_excess": a, "B_excess": b,
                   "worst_excess": max(a,b), "A_minus_floor":a-reference, "B_minus_floor":b-reference,
                   "A_abs_deviation":abs(a-reference), "B_abs_deviation":abs(b-reference),
                   "both_below_0.10": max(a,b) < .10}
            rows.append(row)
            print(f"{seed} {branch:8s}  {a:.9f}  {b:.9f}", flush=True)

    with (directory / "seed-risks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {}
    for branch in names:
        subset = [row for row in rows if row["branch"] == branch]
        result[branch] = {
            "seeds": len(subset), "A_mean": mean(row["A_excess"] for row in subset),
            "B_mean": mean(row["B_excess"] for row in subset),
            "worst_mean": mean(row["worst_excess"] for row in subset),
            "worst_min": min(row["worst_excess"] for row in subset),
            "worst_max": max(row["worst_excess"] for row in subset),
            "both_below_0.10": sum(row["both_below_0.10"] for row in subset),
        }
    atomic_save(directory / "summary.json", {"theory":theory, "branches":result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_default_device("cpu")
    torch.set_num_interop_threads(1)
    torch.set_num_threads(3)
    run(args.out)
