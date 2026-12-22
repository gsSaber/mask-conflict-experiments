"""Exploratory follow-ups; see FOLLOWUP_PROTOCOL.md for hypotheses and caveats."""

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import torch

from .data import EVIDENCE, NUISANCE, OFFSET, Population, combine
from .experiment import save_json, source_hash, train
from .model import TinyDenoiser, branch_model, branch_with_roles


# 对照模型只看初步估计和可见报告。两个视图等权时，统一把报告正确率设为 60%。
def restricted_posterior(x, reliability=0.6):
    s = x[:, 2] - OFFSET
    # Exactly one other value is visible at position 4 or 6.
    v = torch.where(x[:, 4] >= OFFSET, x[:, 4], x[:, 6]) - OFFSET
    candidates = torch.arange(4)[None]
    prior = torch.where(candidates == s[:, None], 0.75, 0.25 / 3)
    reliability = torch.as_tensor(reliability, dtype=torch.float64)
    evidence = torch.where(candidates == v[:, None], reliability, (1 - reliability) / 3)
    q = prior.double() * evidence
    return q / q.sum(-1, keepdim=True)


def oracle_analysis(population):
    result = {}
    for regime, view in population.views.items():
        reliability = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
        q = restricted_posterior(view.x, reliability)
        risk = -(
            view.weight.double()[:, None] * view.posterior.double() * q.log()
        ).sum()
        # 这里对假设的报告可信度求导。网络参数更新是否会造成干扰，另由 experiment.py 中的 probe 测试。
        grad = torch.autograd.grad(risk, reliability)[0]
        result[regime] = {
            "ce": float(risk.detach()),
            "excess": float(risk.detach()) - view.entropy,
            "d_loss_d_reliability_at_0_6": float(grad),
        }
    return result


@torch.no_grad()
def diagnose(model, population, device):
    x = population.views["A"].x
    # 只交换两个身份标记，保持值与遮挡位置不变，以隔离来源身份对预测的影响。
    flipped = x.clone()
    flipped[x == EVIDENCE] = NUISANCE
    flipped[x == NUISANCE] = EVIDENCE
    pa = model(x.to(device)).cpu().double().softmax(-1)
    pb = model(flipped.to(device)).cpu().double().softmax(-1)
    truth_a = population.views["A"].posterior.double()
    mapping_b = {
        tuple(t.tolist()): q.double()
        for t, q in zip(population.views["B"].x, population.views["B"].posterior)
    }
    truth_b = torch.stack([mapping_b[tuple(t.tolist())] for t in flipped])
    metrics = {
        "role_flip_prediction_tv": float((pa - pb).abs().sum(-1).mean() / 2),
        "role_flip_oracle_tv": float((truth_a - truth_b).abs().sum(-1).mean() / 2),
    }
    for regime, view in population.views.items():
        q = restricted_posterior(view.x)
        logp = model(view.x.to(device)).cpu().double().log_softmax(-1)
        metrics[f"restricted_oracle_to_model_kl_{regime}"] = float(
            (view.weight.double()[:, None] * q * (q.log() - logp)).sum()
        )
    return metrics


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = TinyDenoiser(width=checkpoint["width"], routing=checkpoint["routing"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device)


def run(args):
    root = Path(__file__).resolve().parents[1]
    original, output = Path(args.original).resolve(), Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    population = Population()
    views = {k: v.to(args.device) for k, v in population.views.items()}
    manifest = {
        "settings": vars(args),
        "source_sha256": source_hash(root),
        "parent_manifest": json.loads((original / "manifest.json").read_text()),
        "exploratory": True,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    save_json(output / "manifest.json", manifest)
    for relative in [*manifest["source_sha256"], "docs/protocols/FOLLOWUP_PROTOCOL.md"]:
        destination = output / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, destination)
    save_json(output / "restricted_oracle.json", oracle_analysis(population))
    start = time.perf_counter()
    for seed in args.seeds:
        base = load_model(original / f"informative-{seed}-exact.pt", args.device)
        result = {"seed": seed, "diagnostics": {}, "runs": {}}
        for variant in ("exact", "joint", "visibility", "sham", "mc"):
            model = load_model(
                original / f"informative-{seed}-{variant}.pt", args.device
            )
            result["diagnostics"][variant] = diagnose(model, population, args.device)
        on_cpu = copy.deepcopy(base).cpu()
        x = combine(*population.views.values()).x
        with torch.no_grad():
            result["cpu_mps_max_logit_difference"] = float(
                (on_cpu(x) - base(x.to(args.device)).cpu()).abs().max()
            )
        for name, model, steps, lr, cosine in (
            ("long_joint", copy.deepcopy(base), 2000, 0.002, True),
            ("semantic_roles", branch_with_roles(base, "semantic"), 200, 0.0002, False),
            ("position_roles", branch_with_roles(base, "position"), 200, 0.0002, False),
        ):
            result["runs"][name] = train(
                model,
                population,
                views,
                steps,
                lr,
                args.device,
                checkpoints=[100, 200, 500, 1000],
                seed=seed,
                cosine=cosine,
                log_path=output / "training.jsonl",
                label=f"seed{seed}/{name}",
            )
            result["diagnostics"][name] = diagnose(model, population, args.device)
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "width": 48,
                    "routing": "shared",
                    "tagging": getattr(model, "tagging", "none"),
                },
                output / f"{seed}-{name}.pt",
            )
        torch.manual_seed(seed)
        model = TinyDenoiser(width=96).to(args.device)
        result["runs"]["wide_joint"] = train(
            model,
            population,
            views,
            600,
            0.002,
            args.device,
            checkpoints=[100, 300],
            seed=seed,
            cosine=True,
            log_path=output / "training.jsonl",
            label=f"seed{seed}/wide_joint",
        )
        result["diagnostics"]["wide_joint"] = diagnose(model, population, args.device)
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "width": 96,
                "routing": "shared",
            },
            output / f"{seed}-wide_joint.pt",
        )
        sampled = load_model(original / f"informative-{seed}-mc.pt", args.device)
        for name, route in (
            ("mc_joint", "shared"),
            ("mc_visibility", "visibility"),
            ("mc_sham", "sham"),
        ):
            model = branch_model(sampled, route)
            result["runs"][name] = train(
                model,
                population,
                views,
                200,
                0.0002,
                args.device,
                estimator="mc",
                checkpoints=[100],
                seed=seed + 1000,
                log_path=output / "training.jsonl",
                label=f"seed{seed}/{name}",
            )
            result["diagnostics"][name] = diagnose(model, population, args.device)
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "width": 48,
                    "routing": route,
                },
                output / f"{seed}-{name}.pt",
            )
        save_json(output / f"seed-{seed}.json", result)
        print(
            f"FINISHED seed={seed} elapsed={time.perf_counter() - start:.1f}s",
            flush=True,
        )
    torch.manual_seed(11)
    cpu = TinyDenoiser()
    cpu_result = train(
        cpu,
        population,
        population.views,
        600,
        0.002,
        "cpu",
        seed=11,
        checkpoints=[100, 300],
        cosine=True,
        label="cpu_seed11",
    )
    cpu_result["diagnostics"] = diagnose(cpu, population, "cpu")
    save_json(output / "cpu_seed11.json", cpu_result)
    save_json(output / "completed.json", {"wall_seconds": time.perf_counter() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--original", default="results/pilot-v1")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    run(p.parse_args())
