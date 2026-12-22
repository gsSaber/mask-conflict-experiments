"""Identical exposure and two-view gradients, with and without gradient surgery."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector

from .experiment import save_json, synchronize
from .position import init_manifest
from .text_ablation import load_model
from .text_data import LENGTH, TRAIN_LAYOUTS, draw, pair_splits
from .text_experiment import datasets, evaluate, role_sensitivity


def merge(a, b, surgery=False):
    inner = a @ b
    if surgery:
        # PCGrad 只在两梯度内积为负时处理冲突。分别减去沿对方梯度的投影，再取平均。
        cut = inner.clamp_max(0.0)
        ga = a - cut / b.square().sum().clamp_min(1e-30) * b
        gb = b - cut / a.square().sum().clamp_min(1e-30) * a
        return (ga + gb) / 2, inner
    return (a + b) / 2, inner


def fit(model, batch, steps, views, scheme, device):
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
    ps = list(model.parameters())
    count = 32
    syncs, outputs = [], {}
    synchronize(device)
    start = time.monotonic()
    for step in range(steps + 1):
        if step in (0, steps):
            outputs[str(step)] = {
                key: evaluate(model, views[key])
                for key in ("val", "test_new", "test_seen")
            }
            outputs[str(step)]["tv_val"] = role_sensitivity(model, views["val"])
        if step == steps:
            break
        opt.param_groups[0]["lr"] = 0.001 * (
            0.1 + 0.45 * (1 + np.cos(np.pi * step / max(1, steps - 1)))
        )
        gradients = []
        for v in range(2):
            # 错配对照把 B 的批次循环平移半个训练周期。每个视图见到的样本总量与内容保持不变。
            offset = (
                (step + steps // 2) % steps if v and scheme == "independent" else step
            )
            index = slice(offset * count, (offset + 1) * count)
            loss = F.cross_entropy(
                model(batch.x[v, index].reshape(count, LENGTH)), batch.y[index]
            )
            gradients.append(
                parameters_to_vector(torch.autograd.grad(loss, ps)).detach()
            )
        update, inner = merge(*gradients, surgery=scheme == "pcgrad")
        index = 0
        for p in ps:
            n = p.numel()
            p.grad = update[index : index + n].view_as(p)
            index += n
        opt.step()
        # 记录投影前内积为负的批次比例。它不直接表示测试集上出现干扰的比例。
        syncs.append((inner < 0).detach())
    synchronize(device)
    return {
        "snapshots": outputs,
        "steps": steps,
        "seconds": time.monotonic() - start,
        "negative_fraction": float(torch.stack(syncs).float().mean()),
    }


def run(args):
    torch.set_num_threads(4)
    out, original = Path(args.out), Path(args.original)
    init_manifest(out, args)
    protocol = Path(__file__).resolve().parents[1] / "docs/protocols/ROUND3_PROTOCOL.md"
    (out / "source" / protocol.name).write_bytes(protocol.read_bytes())
    start = time.monotonic()
    views = datasets(0.95, args.device, 1024)
    for seed in [11, 22, 33, 44, 55]:
        batch = draw(
            args.steps * 32,
            np.random.default_rng(95000 + seed),
            pair_splits()["train"],
            TRAIN_LAYOUTS,
            0.95,
        ).to(args.device)
        result = {}
        for scheme in ("paired", "independent", "pcgrad", "role"):
            model = load_model(original / f"informative-{seed}.pt", args.device)
            model.scheme = "role" if scheme == "role" else "shared"
            result[scheme] = fit(model, batch, args.steps, views, scheme, args.device)
            result[scheme]["seed"] = seed
            metrics = result[scheme]["snapshots"][str(args.steps)]["test_new"]
            print(
                seed,
                scheme,
                *(round(metrics[v]["excess"], 5) for v in "AB"),
                flush=True,
            )
        save_json(out / f"seed-{seed}.json", result)
    save_json(out / "completed.json", {"wall_seconds": time.monotonic() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--original", default="results/round2-text")
    p.add_argument("--device", default="mps")
    p.add_argument("--steps", type=int, default=600)
    run(p.parse_args())
