"""Teach the source relation during training and remove the auxiliary head at inference."""

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .experiment import save_json, synchronize
from .position import init_manifest
from .text_ablation import load_model
from .text_data import ID, LENGTH, TRAIN_LAYOUTS, draw, pair_splits
from .text_experiment import datasets, evaluate, role_sensitivity, transfer_probe


def report_labels(x):
    slots = x[:, 5:21].reshape(-1, 4, 4)
    # 四个位置中只有两处是真实报告。辅助分类的标签来自人名匹配或报告顺序，填充位置不计分。
    valid = slots[:, :, 1].eq(ID["reports"])
    source = (slots[:, :, 0] == x[:, 24, None]).long()
    order = (valid.long().cumsum(1) - 1).clamp_min(0)
    return valid, source, order


def both_heads(model, aux, x):
    h = model.token(x) + model.tags(torch.zeros_like(x))
    for block in model.blocks:
        h = block(h)
    ans = model.head(model.norm(h[:, -1]))
    # 辅助头读取各报告颜色位置的隐藏状态。预测最终答案时只使用主模型。
    roles = aux(model.norm(h[:, 7:21:4]))
    return ans, roles


@torch.no_grad()
def aux_accuracy(model, aux, batch):
    x = batch.x.flatten(0, 1)
    good, n = 0, 0
    for xs in x.split(128):
        valid, target, _ = report_labels(xs)
        _, out = both_heads(model, aux, xs)
        good += int(((out.argmax(-1) == target) & valid).sum())
        n += int(valid.sum())
    return good / n


def train(model, aux, scheme, batch, test, steps):
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(aux.parameters()), lr=0.001, weight_decay=0
    )
    results = {}
    for step in range(steps + 1):
        if step in {0, steps // 2, steps}:
            results[str(step)] = {
                "test": evaluate(model, test),
                "source_accuracy": aux_accuracy(model, aux, test),
                "counterfactual": role_sensitivity(model, test),
            }
        if step == steps:
            break
        opt.param_groups[0]["lr"] = 0.001 * (
            0.1 + 0.45 * (1 + math.cos(math.pi * step / max(1, steps - 1)))
        )
        sl = slice(step * 32, (step + 1) * 32)
        x = batch.x[:, sl].reshape(64, LENGTH)
        opt.zero_grad(set_to_none=True)
        ans, out = both_heads(model, aux, x)
        valid, source, order = report_labels(x)
        target = order if scheme == "order" else source
        per = F.cross_entropy(out.transpose(1, 2), target, reduction="none")
        # 每道题有两个视图，每个视图有两条报告。辅助损失只在这些报告位置上取平均。
        loss = (
            F.cross_entropy(ans, batch.y[sl].repeat(2))
            + (0 if scheme == "none" else 0.5) * (per * valid).sum() / 128
        )
        loss.backward()
        opt.step()
    return results


def main(args):
    torch.set_num_threads(4)
    out = Path(args.out)
    init_manifest(out, args)
    start = time.monotonic()
    data = datasets(0.95, args.device, 1024)
    for s in args.seeds:
        init = load_model(Path(args.original) / f"informative-{s}.pt", args.device)
        torch.manual_seed(s + 99)
        original_aux = nn.Linear(64, 2).to(args.device)
        batch = draw(
            args.steps * 32,
            np.random.default_rng(95000 + s),
            pair_splits()["train"],
            TRAIN_LAYOUTS,
            0.95,
        ).to(args.device)
        all_rows = {}
        for scheme in ("none", "order", "source"):
            m, aux = copy.deepcopy(init), copy.deepcopy(original_aux)
            rows = train(m, aux, scheme, batch, data["test_new"], args.steps)
            synchronize(args.device)
            p = rows[str(args.steps)]
            p["probe"] = transfer_probe(m, data["probe"], data["test_new"])
            all_rows[scheme] = rows
            torch.save(
                {"model": m.cpu().state_dict(), "aux": aux.cpu().state_dict()},
                out / f"{s}-{scheme}.pt",
            )
            print(
                s,
                scheme,
                [(k, round(p["test"][k]["excess"], 5)) for k in "AB"],
                p["source_accuracy"],
                flush=True,
            )
        save_json(out / f"seed-{s}.json", all_rows)
    save_json(out / "completed.json", {"wall_seconds": time.monotonic() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--original", default="results/round2-text")
    p.add_argument("--device", default="mps")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    main(p.parse_args())
