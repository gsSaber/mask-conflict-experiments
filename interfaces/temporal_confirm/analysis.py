"""Prospectively specified paired evidence and checkpoint-choice evaluation."""

import argparse, csv, collections
import numpy as np
from .common import OUT, REPORT, PILOT, STATES, read, save, sha

EPS = 1e-6
SELECTORS = {
    "format": "both_valid",
    "native_answer": "both_native_correct",
    "single_record_pair": "single_pair",
    "mixed_one_date": "both_acc",
    "mixed_two_dates": "both_pair",
}


def measure(rows, letters):
    groups = collections.defaultdict(dict)
    for r in rows:
        c = r["condition"]
        if c not in ("single", "both"):
            continue
        t = r["target_date_index"]
        oo = tuple(r["option_order"])
        doc = tuple(r["doc_order"])
        assert (
            t in (0, 1)
            and oo in ((0, 1), (1, 0))
            and doc in ([(t,)] if c == "single" else [(0, 1), (1, 0)])
        )
        a, b = r["logits"]
        pA = np.exp(a - np.logaddexp(a, b))
        p = pA if oo[0] == t else 1 - pA
        assert abs(p - r["p_correct"]) < 1e-8
        gold = letters[oo.index(t)]
        key = (oo, doc if c == "both" else ())
        cells = groups[str(r["pair_id"]), c, t]
        assert key not in cells
        cells[key] = (
            float(p),
            float(r["top1_id"] in letters),
            float(r["top1_id"] == gold),
            float(r["option_mass"]),
        )
    out = {}
    for q in sorted({k[0] for k in groups}):
        z = {}
        for c in ("single", "both"):
            x, y = groups[q, c, 0], groups[q, c, 1]
            assert x.keys() == y.keys() and len(x) == (2 if c == "single" else 4)
            x = np.array([x[k] for k in sorted(x)])
            y = np.array([y[k] for k in sorted(y)])
            allrows = np.concatenate((x, y))
            p = allrows[:, 0]
            z[c + "_valid"] = allrows[:, 1].mean()
            z[c + "_native_correct"] = allrows[:, 2].mean()
            z[c + "_strict_pair"] = float((p > 0.5 + EPS).all())
            z[c + "_matched_single_presentation_pair"] = np.mean(
                (x[:, 0] > 0.5 + EPS) & (y[:, 0] > 0.5 + EPS)
            )
            z[c + "_native_matched_pair"] = (x[:, 2] * y[:, 2]).mean()
            z[c + "_mass"] = allrows[:, 3].mean()
            z[c + "_ce"] = -np.log(np.clip(p, 1e-15, 1)).mean()
            correct = np.array([x[:, 0].mean(), y[:, 0].mean()]) > 0.5 + EPS
            z[c + "_acc"] = correct.mean()
            z[c + "_pair"] = float(correct.all())
        out[q] = z
    return out


def dev_select():
    scores = {}
    for state in STATES:
        d = read(PILOT / "scores" / f"{state}.json")
        records = measure(d["rows"], d["signature"]["verbalizer_ids"])
        scores[state] = {
            metric: float(np.mean([x[metric] for x in records.values()]))
            for metric in SELECTORS.values()
        }
    opts = {
        name: max(STATES, key=lambda s: scores[s][metric])
        for name, metric in SELECTORS.items()
    }
    dest = OUT / "dev-selectors.json"
    save(
        dest,
        dict(
            scores=scores,
            selected=opts,
            tie_order=STATES,
            development_data_sha256=sha(PILOT / "data/pairs.json"),
        ),
    )
    print(opts)


def compare(panel):
    dr = OUT / panel
    pairs = read(dr / "pairs.json")
    keys = sorted(str(x["id"]) for x in pairs)
    assert len({p["cluster"] for p in pairs}) == len(keys) == len(set(keys))
    decisions = read(OUT / "dev-selectors.json")["selected"]
    these = {}
    for s in STATES:
        data = read(dr / "scores" / f"{s}.json")
        sig = data["signature"]
        assert (
            sig["pairs_sha256"] == sha(dr / "pairs.json")
            and sig["analysis"] == sha(__file_path())
            and sig["protocol"] == sha(REPORT / "PROTOCOL.md")
            and sig["selector"] == sha(OUT / "dev-selectors.json")
        )
        these[s] = measure(data["rows"], sig["letters"])
        assert sorted(these[s]) == keys
    N = len(keys)
    bootstrap = np.random.default_rng(20261128).integers(N, size=(10000, N))

    def estimate(x):
        m = float(x.mean())
        lo, hi = np.quantile(x[bootstrap].mean(1), [0.025, 0.975])
        return dict(mean=m, ci95=[float(lo), float(hi)])

    def vector(s, k):
        return np.array([these[s][q][k] for q in keys])

    state_means = {
        s: {k: float(vector(s, k).mean()) for k in these[s][keys[0]]} for s in STATES
    }
    deltas = {}
    contrasts = {}
    for k in these["base"][keys[0]]:
        v = np.array([vector(s, k) for s in STATES])
        d = v[1:].mean(0) - v[0]
        deltas[k] = d
        contrasts[k] = dict(
            base=float(v[0].mean()),
            endpoint_mean=float(v[1:].mean()),
            change=estimate(d),
        )
    did = estimate(deltas["both_pair"] - deltas["single_pair"])

    def clears(x, threshold):
        return (
            x["mean"] >= threshold and x["ci95"][0] > 0
            if threshold > 0
            else x["mean"] <= threshold and x["ci95"][1] < 0
        )

    gates = {
        "minimum_n": N >= (24 if panel == "situated" else 32),
        "format_increases": clears(contrasts["both_valid"]["change"], 0.10),
        "mixed_pair_declines": clears(contrasts["both_pair"]["change"], -0.10),
        "selective_decline": clears(did, -0.05),
    }
    # Compare choices frozen on the old development data, with identical test presentations.
    decision = {}
    for name, s in decisions.items():
        ref = decisions["mixed_two_dates"]
        decision[name] = {
            "choice": s,
            **{
                k: estimate(vector(ref, k) - vector(s, k))
                for k in (
                    "both_pair",
                    "both_matched_single_presentation_pair",
                    "both_native_matched_pair",
                    "both_native_correct",
                )
            },
        }
    d = decision["native_answer"]
    useful = (
        clears(d["both_pair"], 0.05)
        and d["both_matched_single_presentation_pair"]["mean"] > 0
        and gates["minimum_n"]
    )
    save(
        dr / "analysis.json",
        dict(
            n=N,
            states=state_means,
            contrasts=contrasts,
            mixed_minus_single_change=did,
            gate=gates,
            replicated=all(gates.values()),
            decisions=decision,
            decision_gate=useful,
        ),
    )
    with (dr / "per-entity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "state", *these["base"][keys[0]]])
        writer.writeheader()
        for s in STATES:
            for k in keys:
                writer.writerow(dict(id=k, state=s, **these[s][k]))
    print(panel, gates, useful)


def __file_path():
    from pathlib import Path

    return Path(__file__)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["selectors", "templama", "situated"])
    a = p.parse_args()
    if a.what == "selectors":
        dev_select()
    else:
        compare(a.what)
