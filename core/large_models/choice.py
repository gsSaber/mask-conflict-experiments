"""Separate full-vocabulary, binary-choice and answer-set gradients."""

import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .adapters import attach
from .evaluate import evaluate
from .runtime import load, logits_at_target, save, summary


def dot(a, b):
    value = 0.0
    for x, y in zip(a, b, strict=True):
        # MPS has no FP64. Chunk CPU reductions to bound temporary memory.
        if x.device.type == "mps":
            for xx, yy in zip(
                x.detach().flatten().split(2**20),
                y.detach().flatten().split(2**20),
                strict=True,
            ):
                value += float(torch.dot(xx.cpu().double(), yy.cpu().double()))
        else:
            value += float((x.double() * y.double()).sum())
    return value


def norm(g):
    return math.sqrt(max(0, dot(g, g)))


def cosine(a, b):
    return dot(a, b) / (norm(a) * norm(b))


def subtract(a, b):
    return [x - y for x, y in zip(a, b)]


def add(a, b):
    return [(x + y) / 2 for x, y in zip(a, b)]


def arrays(e, style, condition, metric):
    return np.asarray(e[str(style)][condition]["rows"][metric], dtype=float)


def summarize_delta(after, before):
    return {
        str(s): {
            v: {
                metric: summary(
                    arrays(after, s, v, metric) - arrays(before, s, v, metric)
                )
                for metric in ("ce", "candidate_ce", "candidate_accuracy")
            }
            for v in ("A", "B", "C")
        }
        for s in (0, 1)
    }


# 选择损失的补充检验。沿用原来 120 道题求方向，另用 256 道新题评估选择能力，不用新题调参数。
def choice_probe(run, weights, name, device="cuda"):
    out = run / "choice" / name
    out.mkdir(parents=True, exist_ok=False)
    probe = json.loads((run / "data.json").read_text())["probe"]
    tests = json.loads((run / "choice-data.json").read_text())
    if device == "mps":
        from .apple import streamed_readout

        with streamed_readout(run, weights, name, probe, tests) as (model, tk, readout):
            measure(model, tk, name, out, probe, tests, readout)
        return
    m, tk = load(weights, "dream", torch.float32)
    if name != "base":
        attach(m)
        checkpoint = torch.load(
            run / f"random-{name}/latest.pt", map_location="cpu", weights_only=False
        )
        assert checkpoint["step"] == 400
        with torch.no_grad():
            for n, p in m.named_parameters():
                if p.requires_grad:
                    p.copy_(checkpoint["adapter"][n].to(p.device))
        del checkpoint
    measure(m, tk, name, out, probe, tests, logits_at_target)


def measure(m, tk, name, out, probe, tests, readout):
    m.eval()
    m.requires_grad_(False)
    last = m.config.num_hidden_layers - 1
    # 无论基础版还是微调版，都只让最后一层原始注意力矩阵参与求导。冻结适配器以保持比较范围一致。
    params = [
        p
        for n, p in m.named_parameters()
        if n.startswith(f"model.layers.{last}.self_attn.")
        and any(f".{q}_proj." in n for q in "qkvo")
        and n.endswith(".weight")
        and (
            n.endswith(".base.weight")
            if name != "base"
            else n.rsplit(".", 2)[-2] in ("q_proj", "k_proj", "v_proj", "o_proj")
        )
    ]
    assert len(params) == 4, [p.shape for p in params]
    for p in params:
        p.requires_grad_(True)
    originals = [p.detach().clone() for p in params]

    start = time.monotonic()
    if m.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    grads = {}
    identity_error = None
    for condition in ("A", "B", "C"):
        gf = [torch.zeros_like(p) for p in params]
        gc = [torch.zeros_like(p) for p in params]
        for offset in range(0, len(probe), 2):
            rs = probe[offset : offset + 2]
            logits = readout(m, rs, 0, condition, tk.pad_token_id)
            candidates = torch.tensor([r["candidates"] for r in rs], device=m.device)
            labels = torch.tensor([r["label"] for r in rs], device=m.device)
            targets = candidates.gather(1, labels[:, None]).squeeze(1)
            options = logits.gather(1, candidates)
            # lf 在整个词表中寻找正确答案，lc 只在 no 和 yes 中比较。两者使用同一道题、同一次前向和相同标签。
            lf = F.cross_entropy(logits, targets, reduction="sum") / len(probe)
            lc = F.cross_entropy(options, labels, reduction="sum") / len(probe)
            check = condition == "A" and offset == 0
            af = torch.autograd.grad(lf, params, retain_graph=True)
            ac = torch.autograd.grad(lc, params, retain_graph=check)
            if check:
                # 两者之差是合法答案总概率的负对数。首批单独求导，核对选择梯度与格式梯度之和。
                ls = (
                    torch.logsumexp(logits, -1) - torch.logsumexp(options, -1)
                ).sum() / len(probe)
                ag = torch.autograd.grad(ls, params)
                difference = [f - c - g for f, c, g in zip(af, ac, ag)]
                identity_error = norm(difference) / max(norm(af), 1e-30)
                assert identity_error < 1e-4, identity_error
                del ag, difference, ls
            for dst, src in zip(gf, af):
                dst.add_(src)
            for dst, src in zip(gc, ac):
                dst.add_(src)
            del af, ac, logits, options, lf, lc
        grads[condition] = {"full": gf, "choice": gc, "set": subtract(gf, gc)}
        print(name, "GRADIENT", condition, flush=True)
    report = {
        "state": name,
        "gradient_identity_relative_error": identity_error,
        "norms": {v: {k: norm(g) for k, g in t.items()} for v, t in grads.items()},
        "pairs": {},
    }
    # A 对 B 改变支持证据，A 对 C 保留证据但改遮别处。比较选择梯度与全梯度的方向，检查格式项是否掩盖差异。
    for v in ("B", "C"):
        ga, gb = grads["A"], grads[v]
        components = {
            "choice_choice": dot(ga["choice"], gb["choice"]),
            "set_set": dot(ga["set"], gb["set"]),
            "choice_set": dot(ga["choice"], gb["set"]),
            "set_choice": dot(ga["set"], gb["choice"]),
        }
        full = dot(ga["full"], gb["full"])
        report["pairs"]["A" + v] = {
            "cosine": {k: cosine(ga[k], gb[k]) for k in ("full", "choice", "set")},
            "full_dot": full,
            "decomposed_dot": components,
            "dot_residual": full - sum(components.values()),
        }
    save(out / "gradient-decomposition.json", report)
    before = evaluate(m, tk, tests, conditions=("A", "B", "C"), readout=readout)
    save(out / "baseline.json", before)
    effects = []
    try:
        for source, g in [
            ("A", grads["A"]["choice"]),
            ("B", grads["B"]["choice"]),
            ("joint", add(grads["A"]["choice"], grads["B"]["choice"])),
        ]:
            n = norm(g)
            assert n > 0 and math.isfinite(n)
            # 这里沿二选一损失的梯度更新。0.002 是追加的小步长检查，用来判断较大位移是否让优化本侧也变差。
            for radius in (0.02, 0.1, 0.002):
                row = {"source": source, "radius": radius}
                raw = {}
                for sign, label in ((-1, "descent"), (1, "ascent")):
                    with torch.no_grad():
                        for p, w, gg in zip(params, originals, g):
                            p.copy_(w + sign * (radius / n) * gg)
                    actual = norm([p.detach() - w for p, w in zip(params, originals)])
                    assert abs(actual - radius) < radius * 0.001
                    after = evaluate(
                        m, tk, tests, conditions=("A", "B", "C"), readout=readout
                    )
                    save(out / f"{source}-{radius}-{label}.json", after)
                    row[label] = summarize_delta(after, before)
                    row[label + "_actual_norm"] = actual
                    raw[label] = after
                # 逐题取下降与上升两步的半差。只有本侧改善、另一侧恶化且在两种措辞下可重复，才支持稳定干扰。
                row["central_choice_ce"] = {
                    str(s): {
                        v: summary(
                            (
                                arrays(raw["descent"], s, v, "candidate_ce")
                                - arrays(raw["ascent"], s, v, "candidate_ce")
                            )
                            / 2
                        )
                        for v in ("A", "B", "C")
                    }
                    for s in (0, 1)
                }
                effects.append(row)
                save(out / "effects.json", effects)
    finally:
        with torch.no_grad():
            for p, w in zip(params, originals):
                p.copy_(w)
    assert all(torch.equal(p, w) for p, w in zip(params, originals))
    save(
        out / "completed.json",
        {
            "state": name,
            "seconds": time.monotonic() - start,
            "restored": True,
            "n_probe": len(probe),
            "n_test": len(tests),
        },
    )
