"""Test the exact value-agreement shortcut and block it in an auxiliary objective."""

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .experiment import save_json
from .learned_role import aux_accuracy, both_heads, report_labels
from .position import init_manifest
from .text_ablation import load_model
from .text_data import ID, LENGTH, MASK, TRAIN_LAYOUTS, TextBatch, draw, pair_splits
from .text_experiment import datasets, evaluate, role_sensitivity


def scramble(x, rng):
    out = x.clone()
    batch = out.reshape(-1, LENGTH)
    count = len(batch)
    device = batch.device
    # 只将初步估计和可见报告替换成独立随机颜色，保留人名、问题、遮挡和布局。
    colors = torch.tensor(rng.integers(4, size=(count, 5)), device=device) + ID["red"]
    batch[:, 3] = colors[:, 0]
    reports = batch[:, 6:21:4] == ID["reports"]
    vals = batch[:, 7:21:4]
    vals.copy_(torch.where(reports & (vals != MASK), colors[:, 1:], vals))
    return out


def shortcut(batch):
    x = batch.x.flatten(0, 1)
    valid, source, _ = report_labels(x)
    values = x[:, 7:21:4]
    visible = (values != MASK) & valid
    # 不读人名也能猜来源。颜色吻合时判定可见报告可信，否则判定隐藏报告可信。
    same = ((values == x[:, 3, None]) & visible).any(1)
    estimate = (visible == same[:, None]).long()
    return float(((estimate == source) & valid).sum() / valid.sum())


def train(m, h, scheme, data, noisy, steps):
    opt = torch.optim.AdamW(
        list(m.parameters()) + list(h.parameters()), lr=0.001, weight_decay=0
    )
    for i in range(steps):
        sl = slice(i * 32, (i + 1) * 32)
        x = data.x[:, sl].reshape(64, LENGTH)
        z = x if scheme == "original_source" else noisy[:, sl].reshape(64, LENGTH)
        opt.param_groups[0]["lr"] = 0.001 * (
            0.1 + 0.45 * (1 + math.cos(math.pi * i / max(1, steps - 1)))
        )
        opt.zero_grad(set_to_none=True)
        # 主任务始终使用原题。只给辅助分类器使用打乱颜色的输入，以检验它是否依赖颜色一致性。
        y = m(x)
        _, aux = both_heads(m, h, z)
        valid, source, order = report_labels(z)
        loss = F.cross_entropy(y, data.y[sl].repeat(2))
        loss = (
            loss
            + 0.5
            * (
                F.cross_entropy(
                    aux.transpose(1, 2),
                    order if scheme == "scrambled_order" else source,
                    reduction="none",
                )
                * valid
            ).sum()
            / 128
        )
        loss.backward()
        opt.step()


def fit(args):
    torch.set_num_threads(4)
    out = Path(args.out)
    init_manifest(out, args)
    start = time.monotonic()
    test = datasets(0.95, args.device, 1024)["test_new"]
    no = TextBatch(
        scramble(test.x, np.random.default_rng(96073)), test.y, test.posterior
    )
    save_json(
        out / "shortcut.json",
        {
            "original": shortcut(test),
            "scrambled": shortcut(no),
            "population": 0.5 * (0.75 * 0.95 + 0.25 * 0.05 / 3 + 0.75),
        },
    )
    for seed in [11, 22, 33]:
        init = load_model(Path(args.original) / f"informative-{seed}.pt", args.device)
        torch.manual_seed(99 + seed)
        head = nn.Linear(64, 2).to(args.device)
        data = draw(
            args.steps * 32,
            np.random.default_rng(95000 + seed),
            pair_splits()["train"],
            TRAIN_LAYOUTS,
            0.95,
        ).to(args.device)
        noisy = scramble(data.x, np.random.default_rng(seed + 110))
        vals = {}
        for scheme in ("original_source", "scrambled_order", "scrambled_source"):
            m, h = copy.deepcopy(init), copy.deepcopy(head)
            train(m, h, scheme, data, noisy, args.steps)
            vals[scheme] = {
                "test": evaluate(m, test),
                "source_accuracy": aux_accuracy(m, h, test),
                "scrambled_accuracy": aux_accuracy(m, h, no),
                "tv": role_sensitivity(m, test),
            }
            print(seed, scheme, vals[scheme], flush=True)
            torch.save(
                {"model": m.cpu().state_dict(), "aux": h.cpu().state_dict()},
                out / f"{seed}-{scheme}.pt",
            )
        save_json(out / f"seed-{seed}.json", vals)
    save_json(out / "completed.json", {"wall_seconds": time.monotonic() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--original", default="results/round2-text")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--steps", type=int, default=900)
    fit(p.parse_args())
