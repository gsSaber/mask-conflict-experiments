"""Post-hoc boundary control: hold evidence/nuisance positions fixed."""

import argparse
import shutil
import time
from pathlib import Path

import torch

from .data import EVIDENCE, Population, View, combine
from .experiment import save_json, source_hash, train
from .model import TinyDenoiser


def fixed_layout_views(population):
    views = {}
    for regime, view in population.views.items():
        keep = view.x[:, 3] == EVIDENCE
        restricted = View(
            view.x[keep],
            view.posterior[keep],
            view.weight[keep] / view.weight[keep].sum(),
        )
        # Retain 32 contexts per view / 64 forward sequences per optimizer step.
        views[regime] = combine(restricted, restricted)
    return views


def run(args):
    root, output = Path(__file__).resolve().parents[1], Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    manifest = {
        "settings": vars(args),
        "source_sha256": source_hash(root),
        "exploratory": True,
        "purpose": "After role-aliasing observations: test whether fixed physical roles remove the plateau.",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    save_json(output / "manifest.json", manifest)
    for relative in [*manifest["source_sha256"], "docs/protocols/FOLLOWUP_PROTOCOL.md"]:
        target = output / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)
    torch.set_num_threads(4)
    population = Population()
    views = {k: v.to(args.device) for k, v in fixed_layout_views(population).items()}
    start = time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = TinyDenoiser().to(args.device)
        result = train(
            model,
            population,
            views,
            600,
            0.002,
            args.device,
            seed=seed,
            checkpoints=[100, 300],
            cosine=True,
            log_path=output / "training.jsonl",
            label=f"fixed_layout/seed{seed}",
        )
        save_json(output / f"seed-{seed}.json", result | {"seed": seed})
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "width": 48,
                "routing": "shared",
                "layout": "fixed",
            },
            output / f"seed-{seed}.pt",
        )
    save_json(output / "completed.json", {"wall_seconds": time.perf_counter() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    run(p.parse_args())
