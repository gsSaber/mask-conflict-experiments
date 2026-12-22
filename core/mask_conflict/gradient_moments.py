"""Measure how much paired minibatches change the gradient-conflict statistic."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector

from .experiment import save_json
from .position import init_manifest
from .text_ablation import load_model
from .text_data import TRAIN_LAYOUTS, draw, pair_splits


def moments(a, b, group):
    n = a.shape[0] // group
    x = a.reshape(n, group, -1).mean(1)
    y = b.reshape(n, group, -1).mean(1)
    # 矩阵第 i 行第 j 列是第 i 批 A 梯度与第 j 批 B 梯度的内积。对角线共享同一批题和答案。
    xy = (x @ y.T).double()
    diagonal = xy.diagonal()
    off = xy[~torch.eye(n, dtype=torch.bool)]
    av = x.mean(0).double()
    bv = y.mean(0).double()
    # 用配对内积的均值减去两个平均梯度的内积，估计共享样本带来的相关噪声。
    pop = torch.dot(av, bv)
    return {
        "paired_mean": float(diagonal.mean()),
        "repaired_mean": float(off.mean()),
        "mean_gradient_dot": float(pop),
        "mean_gradient_cos": float(pop / (av.norm() * bv.norm())),
        "paired_covariance_proxy": float(diagonal.mean() - pop),
        "paired_negative": float((diagonal < 0).double().mean()),
        "repaired_negative": float((off < 0).double().mean()),
        "batch_pairs": 32 * group,
        "n_batches": n,
    }


def run(args):
    torch.set_num_threads(4)
    out = Path(args.out)
    init_manifest(out, args)
    start = time.monotonic()
    for seed in (11, 22, 33, 44, 55):
        m = load_model(Path(args.original) / f"informative-{seed}.pt", args.device)
        b = draw(
            8192,
            np.random.default_rng(33120 + seed),
            pair_splits()["train"],
            TRAIN_LAYOUTS,
            0.95,
        ).to(args.device)
        ps = list(m.parameters())
        chunks = []
        for v in (0, 1):
            vectors = []
            for i in range(0, len(b.y), 32):
                sl = slice(i, i + 32)
                l = F.cross_entropy(m(b.x[v, sl]), b.y[sl])
                vectors.append(
                    parameters_to_vector(torch.autograd.grad(l, ps)).detach().cpu()
                )
            chunks.append(torch.stack(vectors))
        # 将原有批次按组平均来模拟 32、128、512 三种批大小，各个统计量会复用同一批观测。
        result = {str(32 * k): moments(*chunks, k) for k in (1, 4, 16)}
        save_json(out / f"seed-{seed}.json", result)
        print(
            seed,
            [
                (
                    k,
                    round(v["mean_gradient_cos"], 4),
                    round(v["paired_negative"], 4),
                    round(v["repaired_negative"], 4),
                )
                for k, v in result.items()
            ],
            flush=True,
        )
    save_json(out / "completed.json", {"wall_seconds": time.monotonic() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--original", default="results/round2-text")
    p.add_argument("--device", default="mps")
    run(p.parse_args())
