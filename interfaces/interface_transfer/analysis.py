"""Predeclared family replication and candidate-free short-answer scoring."""

import argparse
import collections
import re
import unicodedata
import numpy as np
from temporal_confirm.analysis import measure
from temporal_confirm.common import norm
from .common import ROOT, REPORT, OUT, PANELS, STATES, pairs, read, save, sha


def normalized(text):
    text = "".join(
        c
        for c in unicodedata.normalize("NFKD", text.casefold())
        if not unicodedata.combining(c)
    )
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(w for w in text.split() if w not in {"a", "an", "the"})


def assess(text, aliases, target):
    x = normalized(text)
    al = [{normalized(s) for s in v if normalized(s)} for v in aliases]
    if not al[0] or not al[1] or al[0] & al[1]:
        raise ValueError(f"Ambiguous normalized aliases {aliases}")
    hits = [any(" " + a + " " in " " + x + " " for a in v) for v in al]
    return x in al[target], hits[target] and not hits[1 - target]


def interval(v, idx):
    v = np.asarray(v, dtype=float)
    lo, hi = np.quantile(v[idx].mean(axis=1), [0.025, 0.975])
    return {"mean": float(v.mean()), "ci95": [float(lo), float(hi)]}


def qwen():
    records = {}
    meta = {}
    for state in STATES:
        d = read(OUT / "qwen" / f"{state}.json")
        sig = d["signature"]
        assert (
            sig["protocol"] == sha(REPORT / "PROTOCOL.md")
            and sig["state"] == state
            and d["parity_error"] < 0.001
        )
        assert all(
            sig["panels"][p]
            == sha(ROOT / "results/temporal-confirm" / p / "pairs.json")
            for p in PANELS
        )
        meta[state] = {
            k: d[k] for k in ("seconds", "driver_bytes_sampled", "parity_error")
        }
        records[state] = {
            p: measure([r for r in d["rows"] if r["panel"] == p], sig["letters"])
            for p in PANELS
        }
    import hashlib

    name_hash = lambda title: hashlib.sha256(norm(title).encode()).hexdigest()
    stored = read(OUT / "training-support-hashes.json")
    train_titles = set(stored["hashes"])
    original = ROOT / "results/local-validation/qwen06-v2/data.json"
    if original.exists():
        assert sha(original) == stored["source_file_sha256"]
        assert train_titles == {
            name_hash(t) for x in read(original)["train"] for t in x["titles"]
        }
    outputs = {}
    for panel in PANELS:
        ps = pairs(panel)
        ids = sorted(str(p["id"]) for p in ps)
        n = len(ids)
        assert len(set(ids)) == n and all(
            set(records[s][panel]) == set(ids) for s in STATES
        )
        idx = np.random.default_rng(20261128).integers(n, size=(10000, n))
        states = {}
        vv = {}
        for s in STATES:
            v = {
                k: np.array([records[s][panel][i][k] for i in ids])
                for k in records[s][panel][ids[0]]
            }
            vv[s] = v
            states[s] = {k: float(x.mean()) for k, x in v.items()}
        deltas = {
            k: np.mean([vv[s][k] for s in STATES[1:]], axis=0) - vv["base"][k]
            for k in vv["base"]
        }
        d = {k: interval(v, idx) for k, v in deltas.items()}
        d["mixed_minus_single_pair"] = interval(
            deltas["both_pair"] - deltas["single_pair"], idx
        )
        gates = dict(
            ability_single=states["base"]["single_acc"] >= 0.70,
            ability_mixed=states["base"]["both_pair"] >= 0.20,
            format_gain=d["both_valid"]["mean"] >= 0.10
            and d["both_valid"]["ci95"][0] > 0,
            pair_decline=d["both_pair"]["mean"] <= -0.10
            and d["both_pair"]["ci95"][1] < 0,
            selective=d["mixed_minus_single_pair"]["mean"] <= -0.05
            and d["mixed_minus_single_pair"]["ci95"][1] < 0,
        )
        outputs[panel] = dict(
            n=n,
            states=states,
            changes=d,
            gate=gates,
            result="replicated"
            if all(gates.values())
            else "inconclusive_reading_floor"
            if not (gates["ability_single"] and gates["ability_mixed"])
            else "not_replicated",
            subject_matches_training_support=[
                p["entity"] for p in ps if name_hash(p["entity"]) in train_titles
            ],
        )
    save(OUT / "qwen-analysis.json", dict(panels=outputs, metadata=meta))
    for k, v in outputs.items():
        print(k, v["result"], v["gate"])


def generated():
    all_rows = {}
    metadata = {}
    for s in ("base", "11"):
        dr = OUT / "generation" / s
        info = read(dr / "completed.json")
        sig = read(dr / "signature.json")
        assert (
            info["signature_sha256"] == sha(dr / "signature.json")
            and sig["protocol"] == sha(REPORT / "PROTOCOL.md")
            and info["anchor_error"] < 0.0005
        )
        rows = [v for p in sorted((dr / "batches").glob("*.json")) for v in read(p)]
        assert len(rows) == info["records"] == 4 * sum(len(pairs(p)) for p in PANELS)
        rmap = {
            (r["panel"], str(r["pair_id"]), r["condition"], r["target"]): r
            for r in rows
        }
        assert len(rmap) == len(rows)
        all_rows[s] = rmap
        metadata[s] = info
    assert all(
        all_rows["base"][key]["input_sha256"] == all_rows["11"][key]["input_sha256"]
        for key in all_rows["base"]
    )
    result = {}
    cases = []
    for panel in PANELS:
        ps = pairs(panel)
        inputs = {s: collections.defaultdict(list) for s in ("base", "11")}
        for p in ps:
            for s in inputs:
                for c in ("single", "both"):
                    vals = []
                    for t in (0, 1):
                        r = all_rows[s][panel, str(p["id"]), c, t]
                        exact, span = assess(r["response"], p["aliases"], t)
                        vals.append((exact, span))
                        response = r["response"].strip()
                        # Preserve raw text/IDs in the source rows. Flags below never choose an alias.
                        cases.append(
                            dict(
                                panel=panel,
                                id=p["id"],
                                state=s,
                                condition=c,
                                date=p["dates"][t],
                                answer=p["answers"][t],
                                response=r["response"],
                                exact=exact,
                                unique_span=span,
                                empty=not response,
                                no_stop=r["stop_index"] == 16,
                                letter_or_boolean=bool(
                                    re.fullmatch(
                                        r"(?:a|b|yes|no|true|false)[.?!]?",
                                        response,
                                        re.I,
                                    )
                                ),
                                unresolved_mask=r["remaining_masks"] > 0,
                                decoded_length=r["stop_index"],
                            )
                        )
                    arr = np.asarray(vals)
                    for j, metric in enumerate(("exact", "span")):
                        inputs[s][c + "_" + metric + "_pair"].append(
                            float(arr[:, j].all())
                        )
                        inputs[s][c + "_" + metric + "_date"].append(arr[:, j].mean())
        n = len(ps)
        idx = np.random.default_rng(20261128).integers(n, size=(10000, n))
        stats = {
            s: {m: float(np.mean(x)) for m, x in a.items()} for s, a in inputs.items()
        }
        diff = {
            m: np.asarray(inputs["base"][m]) - inputs["11"][m] for m in inputs["base"]
        }
        diff["selective_exact"] = diff["both_exact_pair"] - diff["single_exact_pair"]
        diffs = {k: interval(v, idx) for k, v in diff.items()}
        ex = diffs["both_exact_pair"]
        sp = diffs["both_span_pair"]
        sel = diffs["selective_exact"]
        gates = dict(
            floor=max(x["single_exact_pair"] for x in stats.values()) >= 0.20,
            both_pair=ex["mean"] >= 0.05 and ex["ci95"][0] > 0,
            single_date=diffs["both_exact_date"]["mean"] > 0,
            alias_crosscheck=sp["mean"] > 0 and sp["ci95"][0] > 0,
        )
        counts = {}
        for s in stats:
            for c in ("single", "both"):
                sub = [
                    r
                    for r in cases
                    if r["panel"] == panel and r["state"] == s and r["condition"] == c
                ]
                counts[s + "/" + c] = {
                    m: sum(r[m] for r in sub)
                    for m in (
                        "empty",
                        "no_stop",
                        "letter_or_boolean",
                        "unresolved_mask",
                    )
                }
                counts[s + "/" + c]["n"] = len(sub)
                counts[s + "/" + c]["mean_decoded_tokens"] = float(
                    np.mean([r["decoded_length"] for r in sub])
                )
        result[panel] = dict(
            n=n,
            states=stats,
            base_minus_11=diffs,
            gates=gates,
            selector_extension=all(gates.values()),
            selective_extension=all(gates.values())
            and sel["mean"] > 0
            and sel["ci95"][0] > 0,
            output_flags=counts,
        )
    save(OUT / "generation-analysis.json", dict(panels=result, metadata=metadata))
    import csv

    with (REPORT / "generated-answers.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cases[0]))
        w.writeheader()
        w.writerows(cases)
    for p, v in result.items():
        print(p, v["states"], v["gates"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["qwen", "generation"])
    a = p.parse_args()
    (qwen if a.group == "qwen" else generated)()
