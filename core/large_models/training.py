"""Dream all-layer random-mask continuation and frozen-checkpoint confirmation."""

import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .adapters import attach
from .evaluate import evaluate
from .runtime import load, save


def special_ids(tk):
    return sorted(
        set(tk.all_special_ids)
        | {i for i, t in tk.added_tokens_decoder.items() if t.special}
    )


def corrupt(r, tk, rng):
    clean = np.asarray(r["variants"][0]["clean"])
    eligible = ~np.isin(clean, special_ids(tk) + [151666])
    eligible[0] = False
    t = float(rng.uniform(0.001, 1))
    picked = (rng.random((2, len(clean))) < t) & eligible
    noisy = np.broadcast_to(clean, picked.shape).copy()
    noisy[picked] = 151666
    return clean, noisy, picked, int(eligible.sum()), t


def objective(m, tk, r, rng):
    clean, x, picked, n, t = corrupt(r, tk, rng)
    x = torch.tensor(x, device=m.device)
    sel = torch.tensor(picked[:, 1:], device=m.device)
    y = torch.tensor(clean[1:], device=m.device).expand(2, -1)
    h = m.model(x, use_cache=False).last_hidden_state[:, :-1]
    if sel.any():
        logits = m.get_output_embeddings()(h[sel]).float()
        loss = F.cross_entropy(logits, y[sel], reduction="sum") / (2 * n * t)
    else:
        loss = h.sum() * 0
    return loss, int(sel.sum()), t


@torch.no_grad()
def denoising(m, tk, rs):
    rng = np.random.default_rng(991127)
    values = [float(objective(m, tk, r, rng)[0]) for r in rs]
    return {"mean": float(np.mean(values)), "rows": values, "fixed_mask_rng": 991127}


def train(run, weights, seed):
    assert json.loads((run / "capability.json").read_text())["passed"]
    out = run / f"random-{seed}"
    out.mkdir(exist_ok=False)
    torch.manual_seed(seed)
    m, tk = load(weights, "dream", torch.bfloat16)
    names, params = attach(m)
    m.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    d = json.loads((run / "data.json").read_text())
    score = lambda v: (
        sum(v[s][k]["candidate_ce"]["mean"] for s in ("0", "1") for k in ("A", "B")) / 4
    )
    base = json.loads((run / "baseline-val.json").read_text())
    best, bstep = score(base), 0

    def state():
        return {
            n: p.detach().cpu().clone()
            for n, p in m.named_parameters()
            if p.requires_grad
        }

    def restore(weights):
        with torch.no_grad():
            for n, p in m.named_parameters():
                if p.requires_grad:
                    p.copy_(weights[n].to(p.device))

    best_state = state()
    base_denoise = denoising(m, tk, d["val"])
    save(out / "baseline-denoising.json", base_denoise)
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    rng = np.random.default_rng(459000 + seed)
    chosen = np.random.default_rng(459100 + seed).integers(
        len(d["train"]), size=(400, 2)
    )
    evaluations = {"0": {"score": best, "val": base, "denoising": base_denoise}}
    times = []
    start = time.monotonic()
    for step in range(1, 401):
        m.train()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 1e-4 * (
            0.1 + 0.45 * (1 + math.cos(math.pi * (step - 1) / 399))
        )
        torch.cuda.synchronize()
        begin = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        losses = []
        counts = []
        rates = []
        for idx in chosen[step - 1]:
            loss, n, t = objective(m, tk, d["train"][int(idx)], rng)
            (loss / 2).backward()
            losses.append(float(loss.detach()))
            counts.append(n)
            rates.append(t)
            del loss
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            raise FloatingPointError((seed, step))
        opt.step()
        torch.cuda.synchronize()
        times.append(time.monotonic() - begin)
        row = {
            "step": step,
            "loss": sum(losses) / 2,
            "masked": counts,
            "rates": rates,
            "gradient_norm": float(norm),
            "seconds": times[-1],
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "lr": opt.param_groups[0]["lr"],
        }
        with (out / "train.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if step % 20 == 0:
            print("TRAIN", seed, step, row, flush=True)
        if step in (100, 200, 400):
            m.eval()
            val = evaluate(m, tk, d["val"], conditions=("A", "B"))
            dl = denoising(m, tk, d["val"])
            metric = score(val)
            evaluations[str(step)] = {"score": metric, "val": val, "denoising": dl}
            if metric < best:
                best, bstep, best_state = metric, step, state()
            save(out / "validation.json", evaluations)
            torch.save(
                {
                    "adapter": state(),
                    "optimizer": opt.state_dict(),
                    "step": step,
                    "seed": seed,
                    "numpy_rng": rng.bit_generator.state,
                },
                out / "latest.pt",
            )
            print("VALIDATION", seed, step, metric, "best", bstep, flush=True)
    torch.save({"adapter": best_state, "step": bstep}, out / "best.pt")
    m.eval()
    final = evaluate(m, tk, d["test"])
    save(out / "test-final.json", final)
    if bstep != 400:
        restore(best_state)
        selected = evaluate(m, tk, d["test"])
    else:
        selected = final
    save(out / "test-selected.json", selected)
    save(
        out / "completed.json",
        {
            "steps": 400,
            "seed": seed,
            "best_step": bstep,
            "best_val": best,
            "train_seconds": sum(times),
            "wall_seconds": time.monotonic() - start,
            "median_step_seconds": float(np.median(times)),
            "trainable_parameters": sum(p.numel() for p in params),
            "modules": len(names),
        },
    )
    print("FINISHED", seed, flush=True)


def confirm(run, weights):
    runs = [run / f"random-{seed}" for seed in (11, 22, 33)]
    assert all((r / "completed.json").exists() for r in runs)
    m, tk = load(weights, "dream", torch.bfloat16)
    d = json.loads((run / "data.json").read_text())
    save(run / "baseline-confirm.json", evaluate(m, tk, d["confirm"]))
    attach(m)
    for r in runs:
        completed = json.loads((r / "completed.json").read_text())
        for endpoint, filename in (("final", "latest.pt"), ("selected", "best.pt")):
            if endpoint == "selected" and completed["best_step"] == 400:
                save(
                    r / "confirm-selected.json",
                    json.loads((r / "confirm-final.json").read_text()),
                )
                continue
            checkpoint = torch.load(
                r / filename, map_location="cpu", weights_only=False
            )
            with torch.no_grad():
                for name, p in m.named_parameters():
                    if p.requires_grad:
                        p.copy_(checkpoint["adapter"][name].to(p.device))
            save(r / f"confirm-{endpoint}.json", evaluate(m, tk, d["confirm"]))
    save(
        run / "confirmation-completed.json",
        {"seeds": [11, 22, 33], "all_training_selections_fixed_first": True},
    )
