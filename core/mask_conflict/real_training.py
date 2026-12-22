"""Multiple optimization steps on real passages, with answer-only and all-mask CE."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .experiment import save_json, synchronize
from .position import init_manifest
from .public_data import get_tokenizer, natural
from .public_experiment import Cache
from .public_model import Adapter, Denoiser


# 双位置监督还需预测前文被遮住的词。从其他视图恢复额外训练标签，当前输入仍保留掩码。
def second_targets(rows, mask):
    indices, labels = [], []
    for v in range(3):
        idx = [r["masked_context"][v] for r in rows]
        ids = []
        for r, i in zip(rows, idx, strict=True):
            # A and C mask distinct controls; B masks the unique repeated target.
            visible = {x[i] for x in r["x"] if x[i] != mask}
            if len(visible) != 1:
                raise ValueError("Secondary target cannot be recovered")
            ids.append(visible.pop())
        indices.append(idx)
        labels.append(ids)
    return indices, labels


def full_loss(ds, adapter, v, ids, secondary, supervise):
    # 主实验只监督末词。下方对照把前文掩码也纳入损失，两种设置评估时都看末词。
    if not supervise:
        return F.cross_entropy(ds.forward(v, ids, adapter), ds.y[ids])
    model = ds.net
    h = ds.h[v, ids]
    h = model.block(h, 11, adapter=adapter, mask=model.mask(ds.lens[ids], h.shape[1]))
    ri = torch.arange(len(h), device=ds.device)
    ind, lab = secondary
    positions = torch.stack((ds.index[ids], ind[v, ids]), dim=1)
    output = model.decode(h[ri[:, None], positions])
    return F.cross_entropy(
        output.flatten(0, 1), torch.stack((ds.y[ids], lab[v, ids]), dim=1).flatten()
    )


def fit(train, test, adapter, seed, steps, branch, both, secondary):
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.0005, weight_decay=0.0)
    rng = np.random.default_rng(8611 + seed)
    data = {}
    for i in range(steps + 1):
        # 第 0 步是每个分支的自身起点。判断联合训练是否双赢，要分别比较 A、B 的终点与起点。
        # 比较单练与联合训练的终点，可以衡量专门优化一侧的额外收益及代价。
        if i in {0, 40, steps}:
            data[str(i)] = test.evaluate(adapter, rows=i == steps)
            print(
                train.net.kind,
                seed,
                "both" if both else "answer",
                branch,
                i,
                [round(data[str(i)][v]["nll"], 4) for v in "ABC"],
                flush=True,
            )
        if i == steps:
            break
        # 同一随机种子让各分支在每一步抽到相同的 16 篇短文，A、B 也共用这些短文。
        ix = torch.tensor(rng.integers(train.n, size=16), device=train.device)
        opt.zero_grad(set_to_none=True)
        a, b = (full_loss(train, adapter, v, ix, secondary, both) for v in [0, 1])
        # 单练去掉另一视图的梯度，保留视图仍占一半权重。C 仅供评估，不参与更新。
        loss = 0.5 * ((branch != "B_only") * a + (branch != "A_only") * b)
        loss.backward()
        opt.step()
    synchronize(train.device)
    return data


def run(args):
    torch.set_num_threads(4)
    out, root, assets = Path(args.out), Path(args.results), Path(args.assets)
    init_manifest(out, args)
    start = time.monotonic()
    for k in args.kinds:
        parent = root / f"round3-{k}"
        old = json.loads((parent / "natural-data.json").read_text())
        # 排除测单步方向和测效果用过的全部短文，再取 640 篇独立训练，避免把评估题拿来练习。
        used = {x["id"] for x in old["probe"] + old["test"]}
        t, mask = get_tokenizer(assets, k)
        rows = [
            x for x in natural(assets / "lambada.jsonl", t, mask) if x["id"] not in used
        ][:640]
        model = Denoiser(k, assets / k / "model.safetensors", args.device)
        train = Cache(model, rows, False)
        test = Cache(model, old["test"], False)
        ind, lab = second_targets(rows, mask)
        second = (
            torch.tensor(ind, device=args.device) - int(not model.md),
            torch.tensor(lab, device=args.device),
        )
        save_json(
            out / f"{k}-split.json",
            {
                "train_ids": [x["id"] for x in rows],
                "test_ids": [x["id"] for x in old["test"]],
                "probe_ids": [x["id"] for x in old["probe"]],
            },
        )
        for seed in args.seeds:
            torch.manual_seed(seed)
            init = Adapter().to(args.device)
            ret = {}
            # 每个种子内，两个监督范围与三个更新目标交叉组合。六个分支从相同适配器初始化出发，分别训练 160 步。
            for both in (False, True):
                for b in ("joint", "A_only", "B_only"):
                    name = f"{'both' if both else 'answer'}_{b}"
                    ret[name] = fit(
                        train,
                        test,
                        copy.deepcopy(init),
                        seed,
                        args.steps,
                        b,
                        both,
                        second,
                    )
            save_json(out / f"{k}-{seed}.json", ret)
        del model, train, test
    save_json(out / "completed.json", {"wall_seconds": time.monotonic() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--results", default="results")
    p.add_argument("--assets", default="results/pretrained-assets")
    p.add_argument("--device", default="mps")
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    p.add_argument(
        "--kinds", nargs="+", choices=["mdlm", "diffugpt"], default=["mdlm", "diffugpt"]
    )
    p.add_argument("--steps", type=int, default=160)
    run(p.parse_args())
