"""Post-run numerical audit of the locked template study (CPU, no model forwards)."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .public_model import Adapter
from .template_controls_report import probe_passes

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("legacy", "minimal", "rules")
BRANCHES = ("joint", "only_A", "only_B")
MODELS = ("mdlm", "diffugpt")
TOL = 1e-6


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def close(actual, expected, label, tol=TOL):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape:
        raise ValueError(f"{label}: shape {a.shape} versus {b.shape}")
    np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=False, err_msg=label)


def probabilities(values, shape):
    p = np.array(values, dtype=float)
    assert p.shape == shape and np.all(p > 0) and np.isfinite(p).all()
    close(p.sum(axis=-1), np.ones(shape[:-1]), "candidate probability mass")
    return p


def data_vectors(rows):
    """Reconstruct all four cyclic relabelings independently of the generator helper."""
    ids = [r["id"] for r in rows]
    n = len(rows)
    assert len(set(ids)) == n
    out = {"id": ids * 4}
    for key in ("template", "domain"):
        out[key] = [r[key] for r in rows] * 4
    shifts = np.repeat(np.arange(4), n)
    for key in ("y", "e", "d", "s"):
        out[key] = (np.tile([r[key] for r in rows], 4) + shifts) % 4
    return out


def oracle(prior, value, ratio):
    """Use integer likelihood ratios: weak 9, evidence 57, pooled 4.5, random 1."""
    labels = np.arange(4)[None, :]
    weights = np.where(labels == prior[:, None], 9.0, 1.0) * np.where(
        labels == value[:, None], ratio, 1.0
    )
    return weights / weights.sum(axis=1, keepdims=True)


def check_inference(raw, dat):
    for key in ("id", "domain", "template"):
        assert raw[key] == dat[key], key
    n = len(dat["y"])
    e, d, s, y = (dat[k] for k in ("e", "d", "s", "y"))
    i = np.arange(n)
    pa, pb, pc = [probabilities(raw["probs_" + v], (n, 4)) for v in ("a", "b", "cf")]
    close(raw["role_tv"], np.abs(pa - pc).sum(axis=1) / 2, "role TV")
    dis = e != s
    assert np.array_equal(raw["discordant"], dis)
    assert [v is not None for v in raw["role_logodds"]] == dis.tolist()
    signed = np.log(pa[i, e] / pa[i, s]) - np.log(pc[i, e] / pc[i, s])
    close([v for v in raw["role_logodds"] if v is not None], signed[dis], "role log odds")
    for v, visible, ratio, p in (("a", e, 57, pa), ("b", d, 1, pb)):
        for field, reliability_ratio in (("kl_", ratio), ("blind_kl_", 4.5)):
            q = oracle(s, visible, reliability_ratio)
            close(raw[field + v], (q * np.log(q / p)).sum(axis=1), field + v)
        close(raw["nll_" + v], -np.log(p[i, y]), "hard NLL")
        assert np.array_equal(raw["accuracy_" + v], p.argmax(axis=1) == y)


def check_extraction(raw, rows):
    n = len(rows)
    assert raw["id"] == [r["id"] for r in rows]
    targets = np.array([r["targets"] for r in rows])
    assert np.array_equal(raw["targets"], targets) and np.all(targets[:, 0] != targets[:, 1])
    p = probabilities(raw["probs"], (n, 2, 4))
    correct = p.argmax(axis=2) == targets
    assert np.array_equal(raw["both_correct"], np.all(correct, axis=1))
    close(raw["accuracy"], correct.mean(axis=1), "extraction individual accuracy")
    ix = np.arange(n)
    t, u = targets.T
    odds = np.log(p[ix, 0, t] / p[ix, 0, u]) + np.log(p[ix, 1, u] / p[ix, 1, t])
    close(raw["query_logodds"], odds, "extraction query log odds")


def check_trace(trace, lengths, seed, steps):
    """Replay the original per-minibatch row draws and both forwards at every step."""
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.integers(len(lengths), size=16) for _ in range(steps)]).astype("<i8")
    assert trace["schedule_sha256"] == digest(idx.tobytes()), seed
    assert trace["steps"] == steps and trace["row_exposures"] == 2 * idx.size
    assert trace["input_tokens"] == int(2 * lengths[idx].sum())
    hist = np.asarray(trace["history"])
    logged = sorted({*range(1, steps + 1, 20), steps})
    assert hist.shape == (len(logged), 3) and np.array_equal(hist[:, 0], logged)
    assert np.isfinite(hist).all() and np.all(hist[:, 1:] >= 0)
    return trace["schedule_sha256"]


def check_probe(probe):
    assert 0 < probe["norm_A"] < np.inf and 0 < probe["norm_B"] < np.inf
    assert -1 - TOL <= probe["cos_AB"] <= 1 + TOL
    flags, displacements = {}, []
    updates = probe["updates"]
    assert len(updates) == 6
    assert {(r["source"], r["radius"]) for r in updates} == {
        (source, radius) for source in ("A", "B", "joint") for radius in (0.05, 0.2)
    }
    for update in updates:
        src, radius = update["source"], update["radius"]
        for key in ("ascent", "descent"):
            assert set(update[key]) == {"A", "B", "norm"}
            close(update[key]["norm"], radius, "actual probe displacement", tol=2e-6)
            displacements.append(abs(update[key]["norm"] - radius))
        descent = np.asarray([update["descent"][v] for v in ("A", "B")])
        ascent = np.asarray([update["ascent"][v] for v in ("A", "B")])
        assert np.isfinite(descent).all() and np.isfinite(ascent).all()
        center = (descent - ascent) * 0.5
        close([update["center"][v] for v in ("A", "B")], center, "central difference", tol=2e-10)
        if src != "joint":
            a, b = (0, 1) if src == "A" else (1, 0)
            flags.setdefault(str(radius), {})[src] = bool(
                descent[a] < 0 and descent[b] > 0 and center[a] < 0 and center[b] > 0
            )
    for f in flags.values():
        f["both"] = f["A"] and f["B"]
    return flags, max(displacements)


def state_vector(file, initial):
    state = torch.load(file, map_location="cpu", weights_only=True)
    assert set(state) == set(initial)
    for name, value in state.items():
        assert value.shape == initial[name].shape and value.dtype == torch.float32
        assert torch.isfinite(value).all()
    return torch.cat([state[k].flatten() for k in initial])


def check_model(out, kind, smoke):
    sizes = [48, 20, 16, 16] if smoke else [1536, 192, 512, 512]
    steps = [2, 2] if smoke else [160, 100]
    seeds = [11] if smoke else [11, 22, 33]
    root = out / kind
    completed = read(root / "completed.json")
    assert completed["sizes"] == sizes and completed["steps"] == steps
    assert completed["seeds"] == seeds and tuple(completed["arms"]) == ARMS
    archived = ROOT / "results" / ("round3-" + kind)
    assert completed["base"] == read(archived / "model.json")
    base_replay = completed["replay"]["base_max_abs_row_nll_error"]
    assert 0 <= base_replay <= 0.003
    summary = {
        "old_test_rows": 16 if smoke else 384,
        "recorded_base_old_test_max_nll_error": base_replay,
        "old_test_continuation_max_nll_errors": {},
        "per_seed_initialization_sha256": {},
        "schedules": {},
        "interference": {},
        "min_checkpoint_displacement": {},
        "max_probe_displacement_error": 0.0,
        "verified_inference_tables": 0,
        "verified_extraction_tables": 0,
    }
    extraction_base = None
    for arm in ARMS:
        p = root / arm
        with gzip.open(p / "data.json.gz", "rt") as f:
            data = json.load(f)
        assert [len(data[k]) for k in ("train", "probe", "test_base", "extraction")] == sizes
        expected = data_vectors(data["test_base"])
        lengths = np.array([len(r["x"][0]) for r in data["train"]])
        assert all(len(r["x"][0]) == len(r["x"][1]) for r in data["train"])

        def inference(stage, expected=expected):
            check_inference(stage, expected)
            summary["verified_inference_tables"] += 1

        def extraction(stage, data=data):
            check_extraction(stage, data["extraction"])
            summary["verified_extraction_tables"] += 1

        first = read(p / "base.json")
        inference(first["inference"])
        extraction(first["extraction"])
        if extraction_base is None:
            extraction_base = first["extraction"]
        else:
            assert first["extraction"] == extraction_base
        assert set(first["cache_max_logit_errors"]) == {"train", "probe", "test"}
        assert all(0 <= x <= 0.003 for x in first["cache_max_logit_errors"].values())
        cross = read(p / "cross.json")
        assert set(cross) == {str(s) for s in seeds}
        displacements = []
        for seed in seeds:
            name = str(seed)
            stored = read(p / f"{seed}.json")
            torch.manual_seed(seed)
            initial = Adapter().state_dict()
            init = torch.cat([x.flatten() for x in initial.values()])
            init_sha = digest(init.numpy().tobytes())
            assert init_sha == stored["init_sha256"]
            summary["per_seed_initialization_sha256"][name] = init_sha
            warm_schedule = check_trace(stored["train"], lengths, seed, steps[0])
            mid = state_vector(p / f"{seed}-step160.pt", initial)
            displacements.append(float(torch.linalg.vector_norm(mid - init)))
            inference(stored["step160"]["inference"])
            extraction(stored["step160"]["extraction"])
            flags, displacement_err = check_probe(stored["probe"])
            assert flags == probe_passes(stored["probe"]), (
                "report interference classification differs"
            )
            summary["interference"].setdefault(arm, {})[name] = flags
            summary["max_probe_displacement_error"] = max(
                summary["max_probe_displacement_error"], displacement_err
            )
            assert set(stored["branches"]) == set(BRANCHES)
            finals = []
            for branch in BRANCHES:
                endpoint = stored["branches"][branch]
                continuation = check_trace(endpoint["train"], lengths, seed + 81, steps[1])
                schedule = {"shared": warm_schedule, "continuation": continuation}
                assert summary["schedules"].setdefault(name, schedule) == schedule
                inference(endpoint["inference"])
                if branch == "joint":
                    extraction(endpoint["extraction"])
                final = state_vector(p / f"{seed}-{branch}.pt", initial)
                displacements.append(float(torch.linalg.vector_norm(final - mid)))
                finals.append(final)
                if not smoke and arm == "legacy":
                    replay_error = endpoint["archive_max_abs_row_nll_error"]
                    assert 0 <= replay_error <= 0.003
                    historical = state_vector(archived / f"{seed}-{branch}.pt", initial)
                    summary["old_test_continuation_max_nll_errors"][f"{seed}-{branch}"] = {
                        "recorded_nll_error": replay_error,
                        "adapter_max_abs_difference": float((historical - final).abs().max()),
                    }
            for i in range(len(finals)):
                for j in range(i):
                    assert not torch.equal(finals[i], finals[j])
            assert set(cross[name]) == set(ARMS)
            assert cross[name][arm] == stored["branches"]["joint"]["inference"], "diagonal mismatch"
            for item in cross[name].values():
                inference(item)
        summary["min_checkpoint_displacement"][arm] = min(displacements)
        assert min(displacements) > 0
    return summary


def audit(out):
    locked = read(out / "locked.json")
    completed = read(out / "completed.json")
    assert tuple(completed["models"]) == MODELS
    assert (
        completed["protocol"]
        == locked["protocol"]
        == digest((ROOT / "reports/template-controls-v1/PROTOCOL.md").read_bytes())
    )
    for name, sha in locked["source_hashes"].items():
        assert digest((ROOT / "mask_conflict" / name).read_bytes()) == sha, name
    results = {k: check_model(out, k, locked["smoke"]) for k in MODELS}
    for key in ("per_seed_initialization_sha256", "schedules"):
        assert results["mdlm"][key] == results["diffugpt"][key]
    return {"verified": True, "smoke": locked["smoke"], "comparison_atol": TOL, "models": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/template-controls-v1")
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run the audit with assertions enabled")
    torch.set_num_threads(2)
    result = json.dumps(audit(args.out), indent=2, allow_nan=False) + "\n"
    if args.write:
        args.write.write_text(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
