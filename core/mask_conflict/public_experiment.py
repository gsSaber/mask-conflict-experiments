"""Pinned-checkpoint paired probes and budget-matched low-rank adaptation."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .experiment import save_json, synchronize
from .position import init_manifest
from .public_data import get_tokenizer, natural, templated
from .public_model import REVISIONS, Adapter, Denoiser, digest


class Cache:
    def __init__(self, net, rows, candidate, batch_size=24):
        self.net, self.rows = net, rows
        self.device = net.device
        self.n = len(rows)
        self.y = torch.tensor([r["y"] for r in rows], device=net.device)
        self.index = torch.tensor(
            [r["index"] - (not net.md) for r in rows], device=net.device
        )
        self.q = (
            torch.tensor([r["q"] for r in rows], device=net.device).transpose(0, 1)
            if candidate
            else None
        )
        self.vocab = (
            torch.tensor([r["c"] for r in rows], device=net.device)
            if candidate
            else None
        )
        self.lens = torch.tensor([len(r["x"][0]) for r in rows], device=net.device)
        length = max(len(r["x"][0]) for r in rows)
        pad = getattr(net, "pad_id", 50256)
        x = [
            [r["x"][v] + [pad] * (length - len(r["x"][v])) for r in rows]
            for v in range(3)
        ]
        self.input_ids = torch.tensor(x, device=net.device)
        h = []
        with torch.no_grad():
            for v in range(3):
                h.append(
                    torch.cat(
                        [
                            net.hidden(
                                self.input_ids[v, i : i + batch_size],
                                self.lens[i : i + batch_size],
                                stop=getattr(net, "cache_layers", 11),
                            )
                            for i in range(0, self.n, batch_size)
                        ]
                    )
                )
        self.h = torch.stack(h)
        synchronize(net.device)

    def forward(self, v, ids, adapter, full=False):
        vocab = self.vocab[ids] if self.vocab is not None and not full else None
        return self.net.suffix(
            self.h[v, ids], self.lens[ids], self.index[ids], adapter, vocab
        )

    def slices(self, size=32):
        for i in range(0, self.n, size):
            yield slice(i, min(i + size, self.n))

    @torch.no_grad()
    def evaluate(self, adapter=None, full=False, views=(0, 1, 2), rows=False):
        summary, probs = {}, {}
        for v in views:
            nll, loss, correct, per_row = [], [], [], []
            for ids in self.slices():
                logits = self.forward(v, ids, adapter, full)
                lp = logits.log_softmax(-1)
                y = self.y[ids]
                if self.vocab is not None and full:
                    y = self.vocab[ids].gather(1, y[:, None])[:, 0]
                nll.append(F.nll_loss(lp, y, reduction="none"))
                correct.append(logits.argmax(-1).eq(y))
                if self.q is not None and not full:
                    q = self.q[v, ids]
                    loss.append((q * (q.clamp_min(1e-30).log() - lp)).sum(-1))
                    per_row.append(lp.exp())
            nll, acc = torch.cat(nll), torch.cat(correct)
            result = {"nll": float(nll.mean()), "acc": float(acc.float().mean())}
            if loss:
                result["excess"] = float(torch.cat(loss).mean())
                probs[v] = torch.cat(per_row)
            if rows:
                result["row_nll"] = nll.tolist()
                result["row_acc"] = acc.tolist()
            summary["ABC"[v]] = result
        if 0 in probs and 2 in probs:
            summary["role_tv"] = float((probs[0] - probs[2]).abs().sum(-1).mean() / 2)
            summary["oracle_tv"] = float(
                (self.q[0] - self.q[2]).abs().sum(-1).mean() / 2
            )
            # Restricted oracle is the pooled reliability of a report with unknown role.
            observed_e = self.input_ids[0]
            a_b_equal = observed_e.eq(self.input_ids[1])
            mask_id = observed_e[0].gather(
                0, (self.index[0] + (not self.net.md)).reshape(1)
            )[0]
            report_position = ((~a_b_equal) & observed_e.ne(mask_id)).long().argmax(-1)
            visible = torch.stack(
                (
                    observed_e.gather(1, report_position[:, None])[:, 0],
                    self.input_ids[1].gather(
                        1,
                        ((~a_b_equal) & self.input_ids[1].ne(mask_id))
                        .long()
                        .argmax(-1)[:, None],
                    )[:, 0],
                )
            )
            likelihood = torch.where(
                visible[:, :, None] == self.vocab[None], 0.60, 0.40 / 3
            )
            blind = self.q[1] * likelihood
            blind = blind / blind.sum(-1, keepdim=True)
            for v in [0, 1]:
                if v in probs:
                    summary["AB"[v]]["blind_kl"] = float(
                        (blind[v] * (blind[v].log() - probs[v].clamp_min(1e-30).log()))
                        .sum(-1)
                        .mean()
                    )
        return summary


def transfer(cache, test, adapter, posterior, directions):
    base = parameters_to_vector(adapter.parameters()).detach().clone()
    g = {}
    for v in directions:
        adapter.zero_grad(set_to_none=True)
        for ids in cache.slices(24):
            logits = cache.forward(v, ids, adapter)
            if posterior:
                loss = -(cache.q[v, ids] * logits.log_softmax(-1)).sum()
            else:
                loss = F.cross_entropy(logits, cache.y[ids], reduction="sum")
            (loss / cache.n).backward()
        g["ABC"[v]] = torch.cat(
            [p.grad.detach().flatten() for p in adapter.parameters()]
        )
    g["joint"] = (g["A"] + g["B"]) / 2
    norm_a, norm_b = g["A"].norm(), g["B"].norm()
    out = {
        "cos_AB": float(F.cosine_similarity(g["A"], g["B"], dim=0)),
        "norm_A": float(norm_a),
        "norm_B": float(norm_b),
        "updates": [],
    }
    if "C" in g:
        out["cos_AC"] = float(F.cosine_similarity(g["A"], g["C"], dim=0))
    before = test.evaluate(adapter, views=directions)
    metric = "excess" if posterior else "nll"
    try:
        for k, v in g.items():
            for radius in (0.05, 0.2):
                row = {"source": k, "radius": radius}
                for sign, label in ((-1, "descent"), (1, "ascent")):
                    with torch.no_grad():
                        actual = base + sign * radius * v / v.norm().clamp_min(1e-30)
                        vector_to_parameters(actual, adapter.parameters())
                        got = test.evaluate(adapter, views=directions)
                        row[label] = {
                            s: got[s][metric] - before[s][metric] for s in got
                        }
                        row[label]["norm"] = float((actual - base).norm())
                row["center"] = {
                    s: (row["descent"][s] - row["ascent"][s]) / 2 for s in before
                }
                out["updates"].append(row)
    finally:
        with torch.no_grad():
            vector_to_parameters(base, adapter.parameters())
        adapter.zero_grad(set_to_none=True)
    return out


def fit(cache, adapter, steps, seed, lr, scheme):
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0)
    rng = np.random.default_rng(seed)
    losses = []
    for step in range(steps):
        ids = torch.tensor(rng.integers(cache.n, size=16), device=cache.device)
        opt.zero_grad(set_to_none=True)
        # Both views run through the identical forward/backward graph.
        la, lb = (
            F.cross_entropy(cache.forward(v, ids, adapter), cache.y[ids])
            for v in range(2)
        )
        loss = 0.5 * (
            (0 if scheme == "only_B" else 1) * la
            + (0 if scheme == "only_A" else 1) * lb
        )
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == steps - 1:
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError((step, scheme, seed))
            losses.append([step + 1, float(la.detach()), float(lb.detach())])
    synchronize(cache.device)
    return losses


def validate(net, cache):
    """Check masked input equivalence for padded, cached, and candidate paths."""
    x = cache.input_ids[0, :4]
    errors = []
    for i in range(4):
        j, length = int(cache.index[i]), int(cache.lens[i])
        direct = net.decode(net.hidden(x[i : i + 1, :length])[:, j])[:, cache.vocab[i]]
        cached = cache.forward(0, slice(i, i + 1), None)
        error = float((direct - cached).abs().max())
        if error > 3e-3:
            raise ValueError(f"Cached vs direct logits: {error}")
        errors.append(error)
    return max(errors)


def run(args):
    out, assets = Path(args.out), Path(args.assets)
    init_manifest(out, args)
    protocol = Path(__file__).resolve().parents[1] / "docs/protocols/ROUND3_PROTOCOL.md"
    (out / "source" / protocol.name).write_bytes(protocol.read_bytes())
    torch.set_num_threads(4)
    started = time.monotonic()
    path = assets / args.kind / "model.safetensors"
    net = Denoiser(args.kind, path, args.device)
    tk, mask = get_tokenizer(assets, args.kind)
    sizes = [64, 32, 32] if args.smoke else [1536, 192, 384]
    model_info = {
        "repo_revision": REVISIONS[args.kind],
        "weight_sha256": digest(path),
        "tokenizer_sha256": digest(assets / args.kind / "tokenizer.json"),
        "mask_id": mask,
        "parameters": net.count,
        "dtype": "float32",
    }
    save_json(out / "model.json", model_info)
    caches = {}
    for key, n, split, templates, seed in (
        ("probe", sizes[1], "probe", [2, 3], 738),
        ("test", sizes[2], "test", [2, 3], 739),
        ("train", sizes[0], "train", [0, 1], 737),
        ("seen", sizes[2], "test", [0, 1], 740),
    ):
        caches[key] = Cache(net, templated(n, split, templates, tk, mask, seed), True)
        print("cached", args.kind, key, n, flush=True)
    save_json(out / "synthetic-data.json", {key: ds.rows for key, ds in caches.items()})
    ds, probe = caches["test"], caches["probe"]
    zero = {
        "test": ds.evaluate(rows=True),
        "seen": caches["seen"].evaluate(),
        "full_vocab": ds.evaluate(full=True, rows=True),
        "cached_vs_direct_logit_error": validate(net, ds),
    }
    save_json(out / "synthetic-zero.json", zero)
    print(
        "zero shot",
        args.kind,
        [(k, ds.evaluate()[k]["excess"]) for k in "AB"],
        flush=True,
    )
    for seed in [11] if args.smoke else [11, 22, 33]:
        torch.manual_seed(seed)
        adapter = Adapter().to(args.device)
        row = {"zero_probe": transfer(probe, ds, adapter, True, (0, 1))}
        row["base_train"] = fit(
            caches["train"], adapter, 3 if args.smoke else 160, seed, 0.001, "joint"
        )
        row["base"] = ds.evaluate(adapter, rows=True)
        row["base_seen"] = caches["seen"].evaluate(adapter)
        row["base_probe"] = transfer(probe, ds, adapter, True, (0, 1))
        for scheme in ("joint", "only_A", "only_B"):
            branch = copy.deepcopy(adapter)
            row[scheme] = {
                "train": fit(
                    caches["train"],
                    branch,
                    2 if args.smoke else 100,
                    seed + 81,
                    0.0005,
                    scheme,
                ),
                "test": ds.evaluate(branch, rows=True),
                "seen": caches["seen"].evaluate(branch),
            }
            torch.save(
                {k: v.cpu() for k, v in branch.state_dict().items()},
                out / f"{seed}-{scheme}.pt",
            )
        save_json(out / f"synthetic-{seed}.json", row)
        print(
            "adapted",
            args.kind,
            seed,
            *[round(row["joint"]["test"][v]["excess"], 5) for v in "AB"],
            flush=True,
        )

    rows = natural(assets / "lambada.jsonl", tk, mask)
    n = min(sizes[1], len(rows) // 3)
    npb, nt = Cache(net, rows[:n], False), Cache(net, rows[n : 3 * n], False)
    save_json(
        out / "natural-data.json",
        {"eligible": len(rows), "probe": npb.rows, "test": nt.rows},
    )
    nat = {"zero": nt.evaluate(rows=True), "probes": {}}
    for seed in [11] if args.smoke else [11, 22, 33]:
        torch.manual_seed(seed)
        nat["probes"][seed] = transfer(
            npb, nt, Adapter().to(net.device), False, (0, 1, 2)
        )
    save_json(out / "natural.json", nat)
    print(
        "natural",
        args.kind,
        [(v, round(nat["zero"][v]["nll"], 5)) for v in "ABC"],
        flush=True,
    )
    save_json(out / "completed.json", {"wall_seconds": time.monotonic() - started})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=sorted(REVISIONS), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--assets", default="results/pretrained-assets")
    p.add_argument("--device", default="mps")
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
