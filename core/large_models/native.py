"""Finite normalized steps on native last-block Q/K/V/O matrices."""

import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .evaluate import evaluate
from .runtime import load, logits_at_target, save, summary


def native_probe(run, weights, batch=4):
    gate = json.loads((run / "capability.json").read_text())
    assert gate["passed"], "Capability gate failed; no dependent mechanism experiment"
    out = run / "native-probe"
    out.mkdir(exist_ok=False)
    assert not (out / "completed.json").exists()
    m, tk = load(weights, "dream", torch.float32)
    data = json.loads((run / "data.json").read_text())
    last = m.config.num_hidden_layers - 1
    params = [
        p
        for n, p in m.named_parameters()
        if n.startswith(f"model.layers.{last}.self_attn.")
        and n.rsplit(".", 2)[-2] in ("q_proj", "k_proj", "v_proj", "o_proj")
        and n.endswith(".weight")
    ]
    assert len(params) == 4
    for p in params:
        p.requires_grad_(True)
    originals = [p.detach().clone() for p in params]
    grads = {}
    start = time.monotonic()
    for condition in ("A", "B"):
        m.zero_grad(set_to_none=True)
        for rs in [data["probe"][i : i + 2] for i in range(0, len(data["probe"]), 2)]:
            logits = logits_at_target(m, rs, 0, condition, tk.pad_token_id)
            y = torch.tensor([r["candidates"][r["label"]] for r in rs], device=m.device)
            (
                F.cross_entropy(logits, y, reduction="sum") / len(data["probe"])
            ).backward()
        grads[condition] = [p.grad.detach().clone() for p in params]
        print("GRADIENT", condition, flush=True)
    m.zero_grad(set_to_none=True)

    def dot(a, b):
        return sum(float((x.double() * y.double()).sum().cpu()) for x, y in zip(a, b))

    ga, gb = grads["A"], grads["B"]
    ng = {k: math.sqrt(dot(v, v)) for k, v in grads.items()}
    cosine = dot(ga, gb) / (ng["A"] * ng["B"])
    before = evaluate(
        m, tk, data["test"], styles=(0,), conditions=("A", "B", "C"), batch=batch
    )
    save(out / "baseline.json", before)
    results = []
    try:
        for source, g in [
            ("A", ga),
            ("B", gb),
            ("joint", [(a + b) / 2 for a, b in zip(ga, gb)]),
        ]:
            norm = math.sqrt(dot(g, g))
            for radius in (0.02, 0.1):
                entry = {"source": source, "radius": radius}
                for sign, label in ((-1, "descent"), (1, "ascent")):
                    with torch.no_grad():
                        for p, w, d in zip(params, originals, g):
                            p.copy_(w + sign * radius / norm * d)
                    after = evaluate(
                        m,
                        tk,
                        data["test"],
                        styles=(0,),
                        conditions=("A", "B", "C"),
                        batch=batch,
                    )
                    save(out / f"{source}-{radius}-{label}.json", after)
                    entry[label] = {
                        v: {
                            metric: summary(
                                np.array(after["0"][v]["rows"][metric])
                                - before["0"][v]["rows"][metric]
                            )
                            for metric in ("ce", "candidate_ce", "candidate_accuracy")
                        }
                        for v in ("A", "B", "C")
                    }
                    entry[label + "_rows"] = {
                        v: np.array(after["0"][v]["rows"]["ce"]).tolist()
                        for v in ("A", "B", "C")
                    }
                entry["central_ce"] = {
                    v: summary(
                        (np.array(entry["descent_rows"][v]) - entry["ascent_rows"][v])
                        / 2
                    )
                    for v in ("A", "B", "C")
                }
                results.append(entry)
                save(
                    out / "effects.json",
                    {"cosine": cosine, "gradient_norms": ng, "updates": results},
                )
    finally:
        with torch.no_grad():
            for p, w in zip(params, originals):
                p.copy_(w)
    save(
        out / "completed.json",
        {
            "cosine": cosine,
            "parameter_count": sum(p.numel() for p in params),
            "seconds": time.monotonic() - start,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "dtype": "float32",
            "restored": all(torch.equal(p, w) for p, w in zip(params, originals)),
        },
    )
