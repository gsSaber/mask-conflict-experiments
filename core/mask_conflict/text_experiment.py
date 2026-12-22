"""Hard-label training, role intervention, and held-out transfer probes."""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .experiment import log_row, save_json, synchronize
from .position import RotaryBlock, init_manifest
from .text_data import (
    LENGTH,
    NEW_LAYOUTS,
    TRAIN_LAYOUTS,
    WORDS,
    counterfactual,
    draw,
    pair_splits,
    role_indices,
)


class TextModel(nn.Module):
    def __init__(self, scheme="shared"):
        super().__init__()
        self.scheme = scheme
        width = 64
        self.token = nn.Embedding(len(WORDS), width)
        self.tags = nn.Embedding(3, width, padding_idx=0)
        nn.init.zeros_(self.tags.weight)
        self.blocks = nn.ModuleList(
            [RotaryBlock(width, 4, LENGTH, fused=True) for _ in range(3)]
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 4)

    def forward(self, x):
        h = self.token(x) + self.tags(role_indices(x, self.scheme))
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h[:, -1]))


def logits(model, batch):
    return model(batch.x.flatten(0, 1)).reshape(2, len(batch.y), 4)


@torch.no_grad()
def evaluate(model, batch, measure_hard=True):
    p = (
        torch.cat(
            [
                logits(model, batch.chunk(slice(i, i + 128))).cpu()
                for i in range(0, len(batch.y), 128)
            ],
            dim=1,
        )
        .double()
        .log_softmax(-1)
    )
    # 超额损失按已知条件分布计算，准确率按抽到的真实颜色计算。首选答案不变时，损失仍可能改变。
    q = batch.posterior.cpu().double()
    entropy = -(q * q.clamp_min(1e-30).log()).sum(-1).mean(-1)
    ce = -(q * p).sum(-1).mean(-1)
    result = {}
    for j, v in enumerate(("A", "B")):
        metrics = {
            "excess": float(ce[j] - entropy[j]),
            "ce": float(ce[j]),
            "bayes_ce": float(entropy[j]),
        }
        if measure_hard:
            y = batch.y.cpu()
            metrics["hard_ce"] = float(-p[j].gather(-1, y[:, None]).mean())
            metrics["hard_accuracy"] = float((p[j].argmax(-1) == y).double().mean())
            metrics["bayes_hard_accuracy"] = float(
                (q[j].argmax(-1) == y).double().mean()
            )
        result[v] = metrics
    return result


@torch.no_grad()
def role_sensitivity(model, batch):
    x = batch.x[0, :256]
    a = model(x).softmax(-1)
    # 对比交换报告者姓名前后的预测分布。总变差距离越大，说明换名对预测影响越大。
    b = model(counterfactual(x)).softmax(-1)
    return {
        "model_tv": float((a - b).abs().sum(-1).mean() / 2),
        "oracle_tv": float(
            (batch.posterior[0, :256] - batch.posterior[1, :256]).abs().sum(-1).mean()
            / 2
        ),
    }


def gradient(model, batch, v, hard=False):
    model.zero_grad(set_to_none=True)
    n = len(batch.y)
    for i in range(0, n, 128):
        sl = slice(i, i + 128)
        p = model(batch.x[v, sl]).log_softmax(-1)
        loss = (
            F.nll_loss(p, batch.y[sl], reduction="sum")
            if hard
            else -(p * batch.posterior[v, sl]).sum()
        )
        (loss / n).backward()
    return torch.cat([p.grad.detach().flatten() for p in model.parameters()])


def gradient_summary(a, b):
    norm_a, norm_b = a.norm(), b.norm()
    return {
        "norm_A": float(norm_a),
        "norm_B": float(norm_b),
        "cosine": float(torch.dot(a, b) / (norm_a * norm_b).clamp_min(1e-30)),
    }


def transfer_probe(model, probe_batch, test_batch):
    # Compute directions from probe pairs, measure consequences on entirely different test pairs.
    base = parameters_to_vector(model.parameters()).detach().clone()
    a, b = (gradient(model, probe_batch, j) for j in range(2))
    # 主诊断用真实后验求方向。这里再用样本中的单一答案求方向，检查结论是否依赖后验信息。
    ah, bh = (gradient(model, probe_batch, j, hard=True) for j in range(2))
    # 探测题只决定更新方向，效果在另一组测试题上计算。两批题的姓名对互不重叠。
    before = evaluate(model, test_batch, measure_hard=False)
    rows = []
    try:
        with torch.no_grad():
            for name, v, norms in (
                ("A", a, (0.005, 0.02)),
                ("B", b, (0.005, 0.02)),
                ("joint", (a + b) / 2, (0.005, 0.02)),
                ("hard_A", ah, (0.02,)),
                ("hard_B", bh, (0.02,)),
            ):
                g = v / v.norm().clamp_min(1e-30)
                for norm in norms:
                    row = {"direction": name, "requested_norm": norm}
                    for label, sign in (("descent", -1), ("ascent", 1)):
                        # 每一方向和步长都回到同一参数起点，避免上一次试探影响下一次。
                        proposal = base + sign * norm * g
                        vector_to_parameters(proposal, model.parameters())
                        test = evaluate(model, test_batch, measure_hard=False)
                        row[label] = {
                            key: test[key]["ce"] - before[key]["ce"]
                            for key in ("A", "B")
                        }
                        row[label]["actual_norm"] = float((proposal - base).norm())
                    # 用对称差分复核单步影响，同时检查两个视图上损失变化的符号。
                    row["center"] = {
                        key: (row["descent"][key] - row["ascent"][key]) / 2
                        for key in ("A", "B")
                    }
                    rows.append(row)
    finally:
        with torch.no_grad():
            vector_to_parameters(base, model.parameters())
        model.zero_grad(set_to_none=True)
    return {
        "posterior_gradients": gradient_summary(a, b),
        "hard_gradients": gradient_summary(ah, bh),
        "updates": rows,
    }


def datasets(reliability, device, n):
    splits = pair_splits()
    definitions = (
        ("val", "val", TRAIN_LAYOUTS),
        ("probe", "probe", NEW_LAYOUTS),
        ("test_seen", "test", TRAIN_LAYOUTS),
        ("test_new", "test", NEW_LAYOUTS),
    )
    return {
        name: draw(
            n if name != "val" else min(n, 512),
            np.random.default_rng(58000 + k),
            splits[split],
            layouts,
            reliability,
        ).to(device)
        for k, (name, split, layouts) in enumerate(definitions)
    }


def train_text(
    model,
    sets,
    args,
    seed,
    steps,
    lr,
    reliability,
    stream,
    label,
    diagnostics,
    objective="joint",
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    train_pairs = pair_splits()["train"]
    n = 32
    batch = draw(
        steps * n,
        np.random.default_rng(stream + seed),
        train_pairs,
        TRAIN_LAYOUTS,
        reliability,
    ).to(args.device)
    checkpoints = {0, 300, 600, steps} if stream == 90000 else {0, steps}
    result = {}
    synchronize(args.device)
    started = time.monotonic()
    # 单边训练把另一边的损失权重设为零。仍对 2n 个样本取平均，保留被选视图在联合训练中的系数。
    weights = torch.tensor(
        {"joint": [1.0, 1.0], "A": [1.0, 0.0], "B": [0.0, 1.0]}[objective],
        device=args.device,
    )[:, None]
    for step in range(steps + 1):
        if step in checkpoints:
            val = evaluate(model, sets["val"])
            snap = {
                "val": val,
                "role_sensitivity": role_sensitivity(model, sets["val"]),
            }
            if step in diagnostics:
                for test in ("test_new", "test_seen"):
                    snap[test] = evaluate(model, sets[test])
                if step in diagnostics["probe_steps"]:
                    snap["probe"] = transfer_probe(
                        model, sets["probe"], sets["test_new"]
                    )
            result[str(step)] = snap
            log_row(
                Path(args.out) / "training.jsonl",
                {
                    "stage": label,
                    "step": step,
                    "val": val,
                    "test": snap.get("test_new"),
                },
            )
            print(
                f"{label} {step:4d}/{steps}: val A={val['A']['excess']:.5f} B={val['B']['excess']:.5f} "
                f"TV={snap['role_sensitivity']['model_tv']:.4f}",
                flush=True,
            )
        if step == steps:
            break
        optimizer.param_groups[0]["lr"] = lr * (
            0.1 + 0.45 * (1 + math.cos(math.pi * step / max(1, steps - 1)))
        )
        x = batch.x[:, step * n : (step + 1) * n].reshape(2 * n, LENGTH)
        # 展开顺序为整批 A 接整批 B，因此把整批真实答案重复两次。训练不读取后验概率。
        y = batch.y[step * n : (step + 1) * n].repeat(2)
        optimizer.zero_grad(set_to_none=True)
        if objective == "joint":
            loss = F.cross_entropy(model(x), y)
        else:
            loss = (
                F.cross_entropy(model(x), y, reduction="none").reshape(2, n) * weights
            ).mean()
        loss.backward()
        optimizer.step()
        if step % 50 == 0 and not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Non-finite loss in {label} at {step}")
    synchronize(args.device)
    return {
        "snapshots": result,
        "parameters": sum(p.numel() for p in model.parameters()),
        "steps": steps,
        "wall_seconds": time.monotonic() - started,
    }


def checkpoint(out, name, model):
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "scheme": model.scheme,
        },
        out / f"{name}.pt",
    )


def run(args):
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Disable CPU fallback")
    torch.set_num_threads(4)
    out = Path(args.out)
    init_manifest(out, args)
    started = time.monotonic()
    info, null = (datasets(r, args.device, args.eval_size) for r in (0.95, 0.25))
    early = min(300, args.steps)
    primary = {"probe_steps": {early, args.steps}, early: True, args.steps: True}
    branches = {"probe_steps": set(), args.branch_steps: True}
    save_json(
        out / "source_pairs.json", {k: v.tolist() for k, v in pair_splits().items()}
    )
    for seed in args.seeds:
        torch.manual_seed(seed)
        init = TextModel().to(args.device)
        result = {}
        # 负对照 null 把可信报告的正确率也降至四选一随机水平，检查冲突是否依赖可靠度差异。
        for name, sets, r in (("informative", info, 0.95), ("null", null, 0.25)):
            model = copy.deepcopy(init)
            result[name] = train_text(
                model,
                sets,
                args,
                seed,
                args.steps,
                0.002,
                r,
                90000,
                f"{name}/{seed}",
                primary,
            )
            checkpoint(out, f"{name}-{seed}", model)
            if name == "informative":
                base = model
        # 三条续训分支都从相同模型出发，复用同一题目序列，分别比较不加标签、标明来源和只标顺序。
        for scheme in ("shared", "role", "sham"):
            model = copy.deepcopy(base)
            model.scheme = scheme
            result[scheme] = train_text(
                model,
                info,
                args,
                seed,
                args.branch_steps,
                0.001,
                0.95,
                95000,
                f"{scheme}/{seed}",
                branches,
            )
            checkpoint(out, f"{scheme}-{seed}", model)
        save_json(out / f"seed-{seed}.json", result)

    all_seeds = [json.loads((out / f"seed-{s}.json").read_text()) for s in args.seeds]
    # Trigger on validation only; test never determines whether to continue training.
    trigger = (
        max(
            np.mean(
                [
                    r["shared"]["snapshots"][str(args.branch_steps)]["val"][v]["excess"]
                    for r in all_seeds
                ]
            )
            for v in ("A", "B")
        )
        >= 0.01
    )
    if trigger and args.long_steps > 0:
        for seed, result in zip(args.seeds, all_seeds, strict=True):
            saved = torch.load(
                out / f"shared-{seed}.pt", map_location="cpu", weights_only=True
            )
            model = TextModel()
            model.load_state_dict(saved["state_dict"])
            model = model.to(args.device)
            result["long"] = train_text(
                model,
                info,
                args,
                seed,
                args.long_steps,
                0.001,
                0.95,
                97000,
                f"long/{seed}",
                {"probe_steps": set(), args.long_steps: True},
            )
            checkpoint(out, f"long-{seed}", model)
            save_json(out / f"seed-{seed}.json", result)
    save_json(
        out / "completed.json",
        {
            "wall_seconds": time.monotonic() - started,
            "long_trigger_validation": bool(trigger),
            "driver_bytes_at_end": torch.mps.driver_allocated_memory()
            if args.device == "mps"
            else None,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--branch-steps", type=int, default=600)
    p.add_argument("--long-steps", type=int, default=1200)
    p.add_argument("--eval-size", type=int, default=1024)
    args = p.parse_args()
    if min(args.steps, args.branch_steps, args.eval_size) < 1 or args.long_steps < 0:
        p.error("Invalid step or evaluation count")
    run(args)
