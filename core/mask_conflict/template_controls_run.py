"""Train and score the three paired template arms without changing the original runs."""

import argparse
import copy
import gc
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .public_data import get_tokenizer
from .public_experiment import Cache, fit, transfer, validate
from .public_model import Adapter, Denoiser, digest
from .template_controls_data import build_arms, extraction_rows, permute_row
from .template_controls_metrics import evaluate_inference, extraction_metrics

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "reports/template-controls-v1/PROTOCOL.md"
ARMS = ("legacy", "minimal", "rules")
SEEDS = (11, 22, 33)


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def save_weights(path, adapter):
    tmp = path.with_suffix(".tmp")
    torch.save({k: v.cpu() for k, v in adapter.state_dict().items()}, tmp)
    tmp.replace(path)


def snapshot(adapter):
    return torch.cat([p.detach().flatten().cpu() for p in adapter.parameters()])


def array_digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


class ScheduledCache:
    """Inspect the exact row indices sent through each training forward."""

    def __init__(self, cache, schedule):
        self.cache = cache
        self.n, self.device = cache.n, cache.device
        self.y = cache.y
        self.schedule = schedule
        self.calls = 0
        self.tokens = 0
        self.lengths = cache.lens.cpu().numpy()

    def forward(self, view, indices, adapter):
        ids = indices.cpu().numpy()
        if view != self.calls % 2 or not np.array_equal(ids, self.schedule[self.calls // 2]):
            raise ValueError("Training IDs or view order did not match the locked schedule")
        self.calls += 1
        self.tokens += int(self.lengths[ids].sum())
        return self.cache.forward(view, indices, adapter)


def train(cache, adapter, steps, seed, lr, scheme):
    schedule = np.random.default_rng(seed).integers(cache.n, size=(steps, 16)).astype("<i8")
    checked = ScheduledCache(cache, schedule)
    history = fit(checked, adapter, steps, seed, lr, scheme)
    if checked.calls != 2 * steps or not torch.isfinite(snapshot(adapter)).all():
        raise ValueError("Incomplete or nonfinite fit")
    return {
        "steps": steps,
        "schedule_sha256": array_digest(schedule),
        "input_tokens": checked.tokens,
        "row_exposures": 32 * steps,
        "history": history,
    }


class Extraction:
    """Cache both report questions in record-major order. They have separate hard targets."""

    @torch.no_grad()
    def __init__(self, net, rows):
        self.net, self.rows, self.batches = net, rows, []
        for start in range(0, len(rows), 12):
            sub = rows[start : start + 12]
            seqs = [seq for r in sub for seq in r["x"]]
            lens = torch.tensor([len(x) for x in seqs], device=net.device)
            length = max(map(len, seqs))
            x = torch.tensor([s + [50256] * (length - len(s)) for s in seqs], device=net.device)
            pos = torch.tensor(
                [r["index"] - int(not net.md) for r in sub for _ in range(2)], device=net.device
            )
            c = torch.tensor([r["c"] for r in sub for _ in range(2)], device=net.device)
            h = net.hidden(x, lens, stop=11)
            if start == 0:
                full = net.decode(net.hidden(x[:1, : len(seqs[0])])[:, pos[0].item()], c[:1])
                fast = net.suffix(h[:1], lens[:1], pos[:1], None, c[:1])
                torch.testing.assert_close(full, fast, atol=0.003, rtol=1e-5)
            self.batches.append((h, lens, pos, c))

    @torch.no_grad()
    def score(self, adapter):
        lp = (
            torch.cat(
                [
                    self.net.suffix(h, lens, pos, adapter, c).log_softmax(-1).cpu()
                    for h, lens, pos, c in self.batches
                ]
            )
            .reshape(-1, 2, 4)
            .numpy()
        )
        targets = [r["targets"] for r in self.rows]
        return {
            **extraction_metrics(lp, targets),
            "id": [r["id"] for r in self.rows],
            "targets": targets,
            "probs": np.exp(lp.astype(float)).tolist(),
        }


class HeldoutLoss:
    """The transfer routine needs just the A/B excess; use original coding, first n rows."""

    def __init__(self, cache, n):
        self.cache, self.n = cache, n

    @torch.no_grad()
    def evaluate(self, adapter, views):
        result = {}
        for v in views:
            chunks = []
            for i in range(0, self.n, 32):
                sl = slice(i, min(i + 32, self.n))
                lp = self.cache.forward(v, sl, adapter).log_softmax(-1).cpu().double()
                q = self.cache.q[v, sl].cpu().double()
                chunks.append((q * (q.log() - lp)).sum(-1))
            result["AB"[v]] = {"excess": float(torch.cat(chunks).mean())}
        return result


def replay(cache, adapter, ref):
    measured = cache.evaluate(adapter, views=(0, 1), rows=True)
    err = max(
        abs(np.asarray(measured[v]["row_nll"]) - np.asarray(ref[v]["row_nll"])).max() for v in "AB"
    )
    if err > 0.003:
        raise ValueError(f"Archived test replay diverged by {err} nats")
    return float(err)


def run_model(kind, out, device, smoke):
    assets = ROOT / "results/pretrained-assets"
    prior = ROOT / "results" / ("round3-" + kind)
    tk, mask = get_tokenizer(assets, kind)
    model_path = assets / kind / "model.safetensors"
    pinned = json.loads((prior / "model.json").read_text())
    if (
        digest(model_path) != pinned["weight_sha256"]
        or digest(assets / kind / "tokenizer.json") != pinned["tokenizer_sha256"]
    ):
        raise ValueError("Unexpected model or tokenizer digest")
    net = Denoiser(kind, model_path, device)
    sizes = (48, 20, 16, 16) if smoke else (1536, 192, 512, 512)
    steps, extra, seeds = (2, 2, (11,)) if smoke else (160, 100, SEEDS)
    train_data, probe_data, test_data = [
        build_arms(n, split, ts, tk, mask, seed)
        for n, split, ts, seed in [
            (sizes[0], "train", [0, 1], 737),
            (sizes[1], "probe", [2, 3], 738),
            (sizes[2], "test", [2, 3], 896031),
        ]
    ]
    extraction_data = extraction_rows(sizes[3], "test", [2, 3], tk, mask, 896032)
    extraction = Extraction(net, extraction_data)
    archive = json.loads((prior / "synthetic-data.json").read_text())
    legacy_cache = Cache(net, archive["test"][:16] if smoke else archive["test"], True)
    archived_zero = json.loads((prior / "synthetic-zero.json").read_text())["test"]
    if smoke:
        archived_zero = {v: {"row_nll": archived_zero[v]["row_nll"][:16]} for v in "AB"}
    replay_info = {"base_max_abs_row_nll_error": replay(legacy_cache, None, archived_zero)}
    test_banks = {}
    for arm in ARMS:
        p = out / kind / arm
        p.mkdir(parents=True, exist_ok=True)
        rows = [permute_row(r, k) for k in range(4) for r in test_data[arm]]
        training, probe = Cache(net, train_data[arm], True), Cache(net, probe_data[arm], True)
        test = Cache(net, rows, True)
        test_banks[arm] = test
        errors = {
            k: validate(net, c) for k, c in (("train", training), ("probe", probe), ("test", test))
        }
        payload = {
            "train": train_data[arm],
            "probe": probe_data[arm],
            "test_base": test_data[arm],
            "extraction": extraction_data,
        }
        with gzip.open(p / "data.json.gz", "wt", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"), allow_nan=False)
        atomic_json(
            p / "base.json",
            {
                "inference": evaluate_inference(test),
                "extraction": extraction.score(None),
                "cache_max_logit_errors": errors,
            },
        )
        for seed in seeds:
            if (p / f"{seed}.json").exists():
                if all((p / f"{seed}-{s}.pt").exists() for s in ("joint", "only_A", "only_B")):
                    print(kind, arm, seed, "reusing previously completed fit", flush=True)
                    continue
                raise RuntimeError("Completed metrics without matching adapter files")
            torch.manual_seed(seed)
            adapter = Adapter().to(device)
            init = array_digest(snapshot(adapter).numpy())
            row = {
                "init_sha256": init,
                "train": train(training, adapter, steps, seed, 0.001, "joint"),
            }
            if not torch.count_nonzero(snapshot(adapter)).item():
                raise ValueError("Empty adapter")
            save_weights(p / f"{seed}-step160.pt", adapter)
            row["step160"] = {
                "inference": evaluate_inference(test, adapter),
                "extraction": extraction.score(adapter),
            }
            before = snapshot(adapter)
            row["probe"] = transfer(probe, HeldoutLoss(test, sizes[2]), adapter, True, (0, 1))
            if not torch.equal(before, snapshot(adapter)):
                raise ValueError("Probe did not restore parameters")
            branches = {}
            for scheme in ("joint", "only_A", "only_B"):
                branch = copy.deepcopy(adapter)
                trace = train(training, branch, extra, seed + 81, 0.0005, scheme)
                result = {"train": trace, "inference": evaluate_inference(test, branch)}
                if scheme == "joint":
                    result["extraction"] = extraction.score(branch)
                if not smoke and arm == "legacy":
                    ref = json.loads((prior / f"synthetic-{seed}.json").read_text())[scheme]["test"]
                    result["archive_max_abs_row_nll_error"] = replay(legacy_cache, branch, ref)
                save_weights(p / f"{seed}-{scheme}.pt", branch)
                branches[scheme] = result
            row["branches"] = branches
            atomic_json(p / f"{seed}.json", row)
            print(kind, arm, seed, "completed fit, held-out updates and three branches", flush=True)
        del training, probe
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
    for eval_arm, test in test_banks.items():
        cross = {}
        for seed in seeds:
            cross[seed] = {}
            for training_arm in ARMS:
                if training_arm == eval_arm:
                    own = json.loads((out / kind / eval_arm / f"{seed}.json").read_text())
                    cross[seed][training_arm] = own["branches"]["joint"]["inference"]
                    continue
                adapter = Adapter().to(device)
                adapter.load_state_dict(
                    torch.load(
                        out / kind / training_arm / f"{seed}-joint.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                cross[seed][training_arm] = evaluate_inference(test, adapter)
        atomic_json(out / kind / eval_arm / "cross.json", cross)
    atomic_json(
        out / kind / "completed.json",
        {
            "base": pinned,
            "replay": replay_info,
            "sizes": sizes,
            "seeds": seeds,
            "steps": [steps, extra],
            "arms": ARMS,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = parser.parse_args()
    out = args.out or ROOT / "results" / (
        "template-controls-smoke-v1" if args.smoke else "template-controls-v1"
    )
    out.mkdir(parents=True, exist_ok=True)
    names = [
        "template_controls_run.py",
        "template_controls_data.py",
        "template_controls_metrics.py",
        "public_data.py",
        "public_experiment.py",
        "public_model.py",
        "text_data.py",
    ]
    lock = {
        "smoke": args.smoke,
        "device": args.device,
        "torch": str(torch.__version__),
        "source_hashes": {name: digest(Path(__file__).parent / name) for name in names},
        "protocol": digest(PROTOCOL),
    }
    f = out / "locked.json"
    if f.exists() and json.loads(f.read_text()) != lock:
        raise ValueError("Run directory belongs to a different configuration or implementation")
    atomic_json(f, lock)
    import fcntl

    with (out / "run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        for kind in ("mdlm", "diffugpt"):
            if not (out / kind / "completed.json").exists():
                run_model(kind, out, args.device, args.smoke)
                gc.collect()
                if args.device == "mps":
                    torch.mps.empty_cache()
        atomic_json(
            out / "completed.json", {"models": ["mdlm", "diffugpt"], "protocol": lock["protocol"]}
        )


if __name__ == "__main__":
    main()
