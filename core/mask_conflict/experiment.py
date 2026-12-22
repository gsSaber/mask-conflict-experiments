import argparse
import copy
import hashlib
import json
import math
import os
import platform
import shutil
import time
from pathlib import Path

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .data import Population, combine
from .model import TinyDenoiser, branch_model


# 计算精确总体损失。先对每种输入的四个可能答案求期望，再按输入出现概率求和。
def loss(model, view):
    logp = model(view.x).log_softmax(-1)
    return -(view.weight[:, None] * view.posterior * logp).sum()


@torch.no_grad()
def evaluate(model, views):
    result = {}
    for regime, view in views.items():
        # Compute reported risks in CPU float64, also when the model uses MPS FP32.
        logp = model(view.x).detach().cpu().double().log_softmax(-1)
        q, w = view.posterior.cpu().double(), view.weight.cpu().double()
        ce = float(-(w[:, None] * q * logp).sum())
        # 交叉熵减去真实条件熵就是超额损失。这样扣除了两种视图本身的信息量差异。
        entropy = view.entropy
        prediction = logp.argmax(-1)
        accuracy = float((w * q.gather(1, prediction[:, None]).squeeze(1)).sum())
        bayes_accuracy = float((w * q.max(-1).values).sum())
        result[regime] = {
            "ce": ce,
            "entropy": entropy,
            "excess": ce - entropy,
            "accuracy": accuracy,
            "bayes_accuracy": bayes_accuracy,
            "accuracy_gap": bayes_accuracy - accuracy,
            "posterior_mse": float((w[:, None] * (logp.exp() - q).square()).sum()),
        }
    result["mean_excess"] = (result["A"]["excess"] + result["B"]["excess"]) / 2
    return result


def gradient(model, view):
    model.zero_grad(set_to_none=True)
    loss(model, view).backward()
    return torch.cat([p.grad.detach().flatten().clone() for p in model.parameters()])


def dot(a, b):
    return float(torch.dot(a.detach().cpu().double(), b.detach().cpu().double()))


def probe(model, views, epsilons=(0.01, 0.03, 0.1)):
    """Exact gradient directions, matched parameter displacement, symmetric checks."""
    base = parameters_to_vector(model.parameters()).detach().clone()
    before = evaluate(model, views)
    # 分别计算两边在同一模型上的梯度。内积只给出一阶预测，实际干扰要看后面的损失变化。
    ga, gb = gradient(model, views["A"]), gradient(model, views["B"])
    na, nb = math.sqrt(dot(ga, ga)), math.sqrt(dot(gb, gb))
    inner = dot(ga, gb)
    groups, offset = {}, 0
    for name, param in model.named_parameters():
        group = (
            ".".join(name.split(".")[:2])
            if name.startswith("blocks.")
            else name.split(".")[0]
        )
        count = param.numel()
        x, y = ga[offset : offset + count], gb[offset : offset + count]
        groups.setdefault(group, {"dot": 0.0, "norm_A_sq": 0.0, "norm_B_sq": 0.0})
        groups[group]["dot"] += dot(x, y)
        groups[group]["norm_A_sq"] += dot(x, x)
        groups[group]["norm_B_sq"] += dot(y, y)
        offset += count
    rows = []
    try:
        for source, g in (("A", ga), ("B", gb), ("joint", (ga + gb) / 2)):
            norm = math.sqrt(dot(g, g))
            if norm < 1e-10:
                continue
            # 把方向归一化，让不同方向在同一 epsilon 下移动相同距离，避免梯度大小混淆比较。
            direction = g / norm
            for epsilon in epsilons:
                row = {
                    "source": source,
                    "epsilon": epsilon,
                    "source_gradient_norm": norm,
                }
                # 每次从 base 出发同时测 A 和 B。下降步使自身受益而另一侧受损，才算该方向出现干扰。
                for sign, label in ((-1, "descent"), (1, "ascent")):
                    with torch.no_grad():
                        vector_to_parameters(
                            base + sign * epsilon * direction, model.parameters()
                        )
                    after = evaluate(model, views)
                    actual = parameters_to_vector(model.parameters()).detach() - base
                    row[label] = {
                        "update_norm": math.sqrt(dot(actual, actual)),
                        "delta_A": after["A"]["ce"] - before["A"]["ce"],
                        "delta_B": after["B"]["ce"] - before["B"]["ce"],
                    }
                for target, gt in (("A", ga), ("B", gb)):
                    predicted = -epsilon * dot(gt, g) / norm
                    # 对称差分抵消正反移动共有的变化，用来复核下降步的符号。
                    symmetric = (
                        row["descent"]["delta_" + target]
                        - row["ascent"]["delta_" + target]
                    ) / 2
                    row["predicted_delta_" + target] = predicted
                    row["symmetric_delta_" + target] = symmetric
                rows.append(row)
    finally:
        with torch.no_grad():
            # 还原探测前的权重，后续训练不会继承试探性更新。
            vector_to_parameters(base, model.parameters())
        model.zero_grad(set_to_none=True)
    return {
        "baseline": before,
        "norm_A": na,
        "norm_B": nb,
        "cosine": inner / (na * nb) if na * nb > 1e-20 else None,
        "dot": inner,
        "groups": groups,
        "updates": rows,
    }


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def save_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temp.replace(path)


def log_row(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def train(
    model,
    population,
    views,
    steps,
    lr,
    device,
    objective="joint",
    estimator="exact",
    seed=0,
    checkpoints=(),
    probe_at=(),
    log_path=None,
    label="",
    cosine=False,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed + 100_000)
    if objective == "joint":
        full = combine(views["A"], views["B"])
    else:
        # Same 64 input sequences and dense forward/backward operations per update.
        full = combine(views[objective], views[objective])
    snapshots, timings = {}, []
    model.train()
    checkpoints = set(checkpoints) | {0, steps}
    for step in range(steps + 1):
        if step in checkpoints:
            metrics = evaluate(model, views)
            snapshots[str(step)] = {"metrics": metrics}
            if step in probe_at:
                snapshots[str(step)]["probe"] = probe(model, views)
            row = {"label": label, "step": step, **metrics}
            if log_path:
                log_row(log_path, row)
            print(
                f"{label} step={step}/{steps} excess A={metrics['A']['excess']:.6f} "
                f"B={metrics['B']['excess']:.6f}",
                flush=True,
            )
        if step == steps:
            break
        if cosine:
            rate = lr * (
                0.1 + 0.9 * (1 + math.cos(math.pi * step / max(1, steps - 1))) / 2
            )
            for group in optimizer.param_groups:
                group["lr"] = rate
        # 精确训练每步遍历全部可见输入。mc 对照改为随机抽取 32 道配对题。
        batch = (
            population.sample_pairs(32, generator, device)
            if estimator == "mc"
            else full
        )
        synchronize(device)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        value = loss(model, batch)
        if not torch.isfinite(value):
            raise FloatingPointError(f"nonfinite loss in {label}, step {step}")
        value.backward()
        optimizer.step()
        synchronize(device)
        timings.append(time.perf_counter() - start)
    return {
        "snapshots": snapshots,
        "training_seconds": sum(timings),
        "step_seconds_median": float(torch.tensor(timings).median())
        if timings
        else 0.0,
        "steps": steps,
        "sequences_per_step": 64,
        "tokens_per_sequence": full.x.shape[1],
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def source_hash(root):
    files = sorted(
        [
            *root.glob("mask_conflict/*.py"),
            *root.glob("tests/*.py"),
            root / "docs/protocols/PROTOCOL.md",
            root / "pyproject.toml",
            root / "uv.lock",
        ]
    )
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if p.exists()
    }


def run(args):
    root = Path(__file__).resolve().parents[1]
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS unavailable; explicitly choose --device cpu for CPU experiments"
        )
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError(
            "Disable MPS CPU fallback so hardware timing remains interpretable"
        )
    torch.set_num_threads(4)
    settings = vars(args) | {"resolved_device": device}
    if args.smoke:
        settings.update(seeds=[11], steps=20, branch_steps=10)
    manifest = {
        "settings": settings,
        "source_sha256": source_hash(root),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "mps_available": torch.backends.mps.is_available(),
            "dtype": "float32",
        },
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if (output / "manifest.json").exists():
        raise FileExistsError(
            f"Use a fresh output directory; refusing to overwrite {output}"
        )
    save_json(output / "manifest.json", manifest)
    for relative in manifest["source_sha256"]:
        destination = output / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, destination)
    all_start = time.perf_counter()
    for condition in settings["conditions"]:
        population = Population(0.95 if condition == "informative" else 0.25)
        views = {k: v.to(device) for k, v in population.views.items()}
        for seed in settings["seeds"]:
            torch.manual_seed(seed)
            initial = TinyDenoiser(width=args.width).to(device)
            result = {
                "condition": condition,
                "seed": seed,
                "entropy": {k: v.entropy for k, v in views.items()},
            }
            steps = settings["steps"]
            checkpoints = sorted({0, min(100, steps // 2), steps // 2, steps})
            for estimator in ("exact", "mc"):
                model = copy.deepcopy(initial)
                label = f"{condition}/seed{seed}/{estimator}"
                result[estimator] = train(
                    model,
                    population,
                    views,
                    steps,
                    args.lr,
                    device,
                    estimator=estimator,
                    seed=seed,
                    checkpoints=checkpoints,
                    probe_at=checkpoints if estimator == "exact" else [steps],
                    log_path=output / "training.jsonl",
                    label=label,
                    cosine=True,
                )
                checkpoint = {
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "width": args.width,
                    "routing": "shared",
                    "seed": seed,
                    "condition": condition,
                    "estimator": estimator,
                    "steps": steps,
                }
                torch.save(checkpoint, output / f"{condition}-{seed}-{estimator}.pt")
                if estimator == "exact":
                    exact_model = copy.deepcopy(model)
            result["branches"] = {}
            branch_steps = settings["branch_steps"]
            for name, objective, routing in (
                ("joint", "joint", "shared"),
                ("A_only", "A", "shared"),
                ("B_only", "B", "shared"),
                ("visibility", "joint", "visibility"),
                ("sham", "joint", "sham"),
            ):
                model = branch_model(exact_model, routing)
                result["branches"][name] = train(
                    model,
                    population,
                    views,
                    branch_steps,
                    args.lr * 0.1,
                    device,
                    objective=objective,
                    seed=seed,
                    checkpoints=[branch_steps // 2],
                    probe_at=[branch_steps]
                    if name in ("joint", "visibility", "sham")
                    else [],
                    log_path=output / "training.jsonl",
                    label=f"{condition}/seed{seed}/{name}",
                )
                torch.save(
                    {
                        "state_dict": {
                            k: v.cpu() for k, v in model.state_dict().items()
                        },
                        "width": args.width,
                        "routing": routing,
                        "condition": condition,
                        "seed": seed,
                        "branch": name,
                    },
                    output / f"{condition}-{seed}-{name}.pt",
                )
            save_json(output / f"{condition}-{seed}.json", result)
            print(
                f"FINISHED {condition} seed={seed} elapsed={time.perf_counter() - all_start:.1f}s",
                flush=True,
            )
    memory = {}
    if device == "mps":
        memory = {
            "driver_allocated_bytes_at_end": torch.mps.driver_allocated_memory(),
            "tensor_allocated_bytes_at_end": torch.mps.current_allocated_memory(),
            "recommended_max_bytes": torch.mps.recommended_max_memory(),
            "note": "Current allocations, not a measured peak.",
        }
    save_json(
        output / "completed.json",
        {
            "wall_seconds": time.perf_counter() - all_start,
            "memory": memory,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    )


def parser():
    p = argparse.ArgumentParser(
        description="Mask-structure conflict: exact population experiment"
    )
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    p.add_argument(
        "--conditions",
        nargs="+",
        choices=["informative", "null"],
        default=["informative", "null"],
    )
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--branch-steps", type=int, default=200)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--smoke", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
