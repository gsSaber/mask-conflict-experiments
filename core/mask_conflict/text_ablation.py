"""Exposure-matched single-view controls and post-intervention probes."""

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from .experiment import save_json
from .position import init_manifest
from .text_data import COLORS, ID, MASK
from .text_experiment import (
    TextModel,
    checkpoint,
    datasets,
    logits,
    train_text,
    transfer_probe,
)


def load_model(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = TextModel(saved["scheme"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device)


@torch.no_grad()
def role_blind(model, test):
    lps = (
        torch.cat(
            [
                logits(model, test.chunk(slice(i, i + 128))).cpu()
                for i in range(0, len(test.y), 128)
            ],
            dim=1,
        )
        .double()
        .log_softmax(-1)
    )
    x = test.x.cpu()
    offset = ID[COLORS[0]]
    values = x[:, :, 7:21:4]
    reports = x[:, :, 6:21:4] == ID["reports"]
    visible = torch.where(reports & values.ne(MASK), values - offset, 0).sum(dim=-1)
    match = visible[:, :, None] == torch.arange(len(COLORS))
    # B 的随机报告不提供信息，因此可从 B 取出只依赖初步估计的分布。
    prior = test.posterior[1].cpu().double()
    # 若不读姓名，等权混合的报告准确率为 (0.95 + 0.25) / 2 = 0.60。以此建立参照预测。
    blind = prior * torch.where(match, 0.60, 0.40 / 3).double()
    blind /= blind.sum(dim=-1, keepdim=True)
    correct = test.posterior.cpu().double()
    # 这里比较参照预测与模型有多接近。下一行比较真实后验与参照预测，衡量忽略来源的代价。
    model_kl = (blind * (blind.log() - lps)).sum(-1).mean(-1)
    blind_excess = (correct * (correct.log() - blind.log())).sum(-1).mean(-1)
    return {
        v: {
            "blind_to_model_kl": float(model_kl[j]),
            "blind_excess": float(blind_excess[j]),
        }
        for j, v in enumerate("AB")
    }


def run(args):
    torch.set_num_threads(4)
    src, out = Path(args.original), Path(args.out)
    parent = json.loads((src / "manifest.json").read_text())["settings"]
    if not (src / "completed.json").exists():
        raise RuntimeError("Complete the main text experiment before running ablations")
    args.eval_size = parent["eval_size"]
    args.branch_steps = parent["branch_steps"]
    args.seeds = parent["seeds"]
    init_manifest(out, args)
    sets = datasets(0.95, args.device, args.eval_size)
    started = time.monotonic()
    for seed in args.seeds:
        base = load_model(src / f"informative-{seed}.pt", args.device)
        result = {}
        # 两次均复制同一已训练模型，复用联合续训分支的数据流。仅改变哪边的损失参与参数更新。
        for v in "AB":
            model = copy.deepcopy(base)
            key = f"only_{v}"
            result[key] = train_text(
                model,
                sets,
                args,
                seed,
                args.branch_steps,
                0.001,
                0.95,
                95000,
                f"{key}/{seed}",
                {"probe_steps": set(), args.branch_steps: True},
                objective=v,
            )
            checkpoint(out, f"{key}-{seed}", model)
        for key in ("informative", "shared", "role", "sham", "long"):
            path = src / f"{key}-{seed}.pt"
            if path.exists():
                model = base if key == "informative" else load_model(path, args.device)
                result[key] = {"role_blind": role_blind(model, sets["test_new"])}
                if key != "informative":
                    result[key]["probe"] = transfer_probe(
                        model, sets["probe"], sets["test_new"]
                    )
        save_json(out / f"seed-{seed}.json", result)
        print(f"finished ablations seed={seed}", flush=True)
    save_json(out / "completed.json", {"wall_seconds": time.monotonic() - started})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--original", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="mps")
    run(p.parse_args())
