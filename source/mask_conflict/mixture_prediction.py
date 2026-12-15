"""Test the fixed-mixture predictions on the exact finite denoising population."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from .data import Population, combine
from .experiment import loss
from .followup import restricted_posterior
from .model import TinyDenoiser, branch_with_roles


CONDITIONS = {"low": (.25, .95), "reference": (.5, .95), "high": (.75, .95), "matched": (.70, .75)}
SEEDS = (11, 22, 33, 44, 55)
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "reports/mixture-prediction/PROTOCOL.md"


def total_variation(p, q):
    return float((p - q).abs().sum(-1).mean() / 2)


def conditional_kl(target, prediction, weights):
    return float((weights.double()[:, None] * target * (target.log() - prediction.log())).sum())


def exact_inputs(population, weight, reliability):
    pooled = weight * reliability + (1 - weight) * .25
    records = {}
    for view, data in population.views.items():
        # Sort by token IDs so two environments always compare the same visible input.
        order = sorted(range(len(data.x)), key=lambda i: data.x[i].tolist())
        x = data.x[order]
        q = data.posterior[order].double()
        q = q / q.sum(-1, keepdim=True)
        blind = restricted_posterior(x, pooled)
        records[view] = (x, q, blind, data.weight[order])
    return records


def measure(model, records):
    out = {}
    with torch.no_grad():
        for view, (x, truth, blind, weights) in records.items():
            probs = model(x).double().softmax(-1)
            out[view] = {
                "probabilities": probs.tolist(),
                "excess": conditional_kl(truth, probs, weights),
                "pooled_excess": conditional_kl(truth, blind, weights),
                "pooled_to_model_kl": conditional_kl(blind, probs, weights),
            }
    return out


def train(population, weight, tag, seed):
    torch.manual_seed(seed)
    model = TinyDenoiser()
    if tag != "shared":
        model = branch_with_roles(model, tag)
    a, b = population.views.values()
    data = combine(a, b)
    data.weight = torch.cat([a.weight * weight, b.weight * (1 - weight)])
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=0.)
    for step in range(600):
        opt.param_groups[0]["lr"] = .002 * (.1 + .9 * (1 + math.cos(math.pi * step / 599)) / 2)
        opt.zero_grad(set_to_none=True)
        objective = loss(model, data)
        if not torch.isfinite(objective):
            raise FloatingPointError((seed, weight, tag, step))
        objective.backward()
        opt.step()
    return model.eval()


def atomic_save(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest():
    h = hashlib.sha256()
    for path in (PROTOCOL, Path(__file__), *(Path(__file__).with_name(f) for f in ("model.py", "data.py", "experiment.py", "followup.py"))):
        h.update(path.read_bytes())
    return h.hexdigest()


def run(args):
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    fingerprint = digest()
    records = {}
    populations = {}
    for name, (weight, reliability) in CONDITIONS.items():
        populations[name] = Population(reliability)
        records[name] = exact_inputs(populations[name], weight, reliability)
    for v in "AB":
        a, b = records["reference"][v], records["matched"][v]
        assert torch.equal(a[0], b[0]) and torch.allclose(a[2], b[2], atol=1e-12, rtol=0)
    separation = total_variation(records["reference"]["A"][1], records["matched"]["A"][1])
    assert separation > 0 and total_variation(records["reference"]["B"][1], records["matched"]["B"][1]) < 1e-7
    for seed in args.seeds:
        for name, (weight, _) in CONDITIONS.items():
            branches = ("shared", "semantic", "position") if name in ("reference", "matched") else ("shared",)
            for tag in branches:
                path = out / f"{seed}-{name}-{tag}.json"
                if path.exists():
                    if json.loads(path.read_text())["fingerprint"] != fingerprint:
                        raise ValueError(f"Existing run uses a different protocol or implementation: {path}")
                    continue
                metrics = measure(train(populations[name], weight, tag, seed), records[name])
                atomic_save(path, {"fingerprint": fingerprint, "seed": seed, "condition": name, "branch": tag,
                                   "torch": str(torch.__version__), "device": "cpu", "steps": 600, "views": metrics})
                print(seed, name, tag, *(round(metrics[v]["excess"], 6) for v in "AB"), flush=True)
    if args.summarize:
        comparisons, curve = {}, {}
        for seed in SEEDS:
            def read(name, tag):
                data = json.loads((out / f"{seed}-{name}-{tag}.json").read_text())
                assert data["fingerprint"] == fingerprint
                return data["views"]
            distances = {}
            improves = []
            for tag in ("shared", "semantic", "position"):
                pair = [read(n, tag) for n in ("reference", "matched")]
                distances[tag] = {v: total_variation(*(torch.tensor(p[v]["probabilities"], dtype=torch.float64) for p in pair)) for v in "AB"}
            for name in ("reference", "matched"):
                shared, semantic = read(name, "shared"), read(name, "semantic")
                improves.extend(semantic[v]["excess"] < shared[v]["excess"] for v in "AB")
            passed = (max(distances["shared"].values()) <= .2 * separation
                      and distances["semantic"]["A"] >= .5 * separation
                      and distances["semantic"]["A"] > distances["position"]["A"]
                      and distances["semantic"]["B"] <= .2 * separation and all(improves))
            comparisons[seed] = {"TV": distances, "semantic_risk_improves_in_all_four": all(improves), "pass": passed}
            for name in CONDITIONS:
                cells = read(name, "shared")
                curve.setdefault(name, {})[seed] = {
                    v: {k: cells[v][k] for k in ("excess", "pooled_excess", "pooled_to_model_kl")} for v in "AB"}
        passes = sum(c["pass"] for c in comparisons.values())
        atomic_save(out / "summary.json", {"fingerprint": fingerprint, "oracle_separation": separation,
                     "seeds": comparisons, "curve": curve, "passed_seeds": passes, "advance": passes >= 4})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/mixture-prediction")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args)
