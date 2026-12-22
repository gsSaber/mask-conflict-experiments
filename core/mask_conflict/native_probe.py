"""Check transfer directly in the final attention matrices, without a LoRA basis."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .experiment import save_json
from .position import init_manifest
from .public_experiment import Cache
from .public_model import Denoiser


# 模板题以解析后验计分，短文以真实末词计分。将分批损失之和除以探测集总数，避免不足一批的尾部样本被高估。
def gradients(net, probe, views, params):
    result = {}
    for v in views:
        for p in params:
            p.grad = None
        for ids in probe.slices(24):
            lp = probe.forward(v, ids, None).log_softmax(-1)
            if probe.q is None:
                loss = F.nll_loss(lp, probe.y[ids], reduction="sum")
            else:
                loss = -(probe.q[v, ids] * lp).sum()
            (loss / probe.n).backward()
        result["ABC"[v]] = torch.cat([p.grad.detach().flatten() for p in params])
    return result


@torch.no_grad()
def measure(test, views):
    values = {}
    for v in views:
        pieces = []
        for ids in test.slices(24):
            lp = test.forward(v, ids, None).log_softmax(-1)
            if test.q is None:
                loss = F.nll_loss(lp, test.y[ids], reduction="none")
            else:
                loss = -(test.q[v, ids] * lp).sum(dim=-1)
            pieces.append(loss.cpu().double())
        values["ABC"[v]] = torch.cat(pieces).numpy()
    return values


# 直接扰动最后一层注意力原矩阵，检查小步干扰是否也出现在 LoRA 以外。两种参数空间的步长不能直接比较。
def perturb(net, probe, test, views):
    keys = (
        ["backbone.blocks.11.attn_qkv.weight", "backbone.blocks.11.attn_out.weight"]
        if net.md
        else [
            "denoise_model.h.11.attn.c_attn.weight",
            "denoise_model.h.11.attn.c_proj.weight",
        ]
    )
    keys = getattr(net, "probe_keys", keys)
    params = [net.w[k].detach().requires_grad_(True) for k in keys]
    for k, p in zip(keys, params, strict=True):
        net.w[k] = p
    base = [p.detach().clone() for p in params]
    # 先记录测试题逐题损失，方向只从 probe 求得。A、B 的梯度夹角只是线索，实际影响要在 test 上测量。
    before = measure(test, views)
    groups = gradients(net, probe, views, params)
    result = {
        "cos_AB": float(F.cosine_similarity(groups["A"], groups["B"], dim=0)),
        "rows": [],
    }
    if "C" in groups:
        result["cos_AC"] = float(F.cosine_similarity(groups["A"], groups["C"], dim=0))
    groups["joint"] = (groups["A"] + groups["B"]) / 2
    try:
        for name, g in groups.items():
            # 统一位移长度。正负两步均相对原权重 base 构造，不能在前一方向的结果上继续移动。
            unit = g / g.norm().clamp_min(1e-30)
            for radius in (0.005, 0.02):
                row = {"source": name, "radius": radius}
                for label, sign in (("descent", -1), ("ascent", 1)):
                    offset = 0
                    with torch.no_grad():
                        for p, b in zip(params, base, strict=True):
                            n = p.numel()
                            p.copy_(
                                b
                                + sign
                                * radius
                                * unit[offset : offset + n].reshape_as(p)
                            )
                            offset += n
                    losses = measure(test, views)
                    row[label] = {
                        v: float(np.mean(losses[v] - before[v])) for v in before
                    }
                    if radius == 0.02 and label == "descent":
                        # 保留逐题变化供配对抽样。差值为新损失减原损失，负数代表改善，正数代表恶化。
                        row["row_delta"] = {
                            v: (losses[v] - before[v]).tolist() for v in before
                        }
                row["center"] = {
                    v: (row["descent"][v] - row["ascent"][v]) / 2 for v in before
                }
                result["rows"].append(row)
    # 测量结束后还原参数、关闭求导并清空梯度，避免影响后续任务。
    finally:
        with torch.no_grad():
            for p, b in zip(params, base, strict=True):
                p.copy_(b)
                p.requires_grad_(False)
                p.grad = None
    return result


def run(args):
    torch.set_num_threads(4)
    out = Path(args.out)
    init_manifest(out, args)
    started = time.monotonic()
    for kind in ("mdlm", "diffugpt"):
        path = Path(args.results) / f"round3-{kind}"
        mdl = Path(args.assets) / kind / "model.safetensors"
        net = Denoiser(kind, mdl, args.device)
        for file, candidate in (("synthetic", True), ("natural", False)):
            dat = json.loads((path / f"{file}-data.json").read_text())
            probe, test = (Cache(net, dat[key], candidate) for key in ("probe", "test"))
            result = perturb(net, probe, test, (0, 1) if candidate else (0, 1, 2))
            save_json(out / f"{kind}-{file}.json", result)
            print(
                kind,
                file,
                result["cos_AB"],
                [
                    (r["source"], r["descent"])
                    for r in result["rows"]
                    if r["radius"] == 0.02
                ],
                flush=True,
            )
            del probe, test
        del net
    save_json(out / "completed.json", {"wall_seconds": time.monotonic() - started})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--results", default="results")
    p.add_argument("--assets", default="results/pretrained-assets")
    p.add_argument("--device", default="mps")
    run(p.parse_args())
