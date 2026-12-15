"""Independent raw-string CPU readout checks and panel/count checks for widened evaluation."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from .public_data import DOMAINS, NAMES, get_tokenizer
from .public_model import Adapter, Denoiser, digest
from .template_controls_metrics import inference_metrics
from .template_controls_run import atomic_json
from .template_width_data import ARMS, NEW, prompt, values
from .template_width_report import arrays
from .template_width_run import MODELS, OUT, ROOT, V1, assets_and_adapters, families
from .text_data import pair_splits


def independent_seq(tk, mask, r, text, shift, view, extract):
    fields, physical = values(r, shift, flip=(view == 2))
    if extract:
        fields["q"] = r["names"][view]

    def tokens(raw):
        return [50256] + tk.encode(text.format(**raw), add_special_tokens=False).ids

    original = tokens(fields)
    kind = DOMAINS[r["domain"]][1]
    c = [tk.encode(" " + v, add_special_tokens=False).ids[0] for v in kind]

    # Derive each to-be-masked position by an actual string rerender.
    def position(slot):
        other = dict(fields)
        other[slot] = " " + kind[(1 + kind.index(fields[slot].strip())) % 4]
        diffs = [i for i, (a, b) in enumerate(zip(original, tokens(other), strict=True)) if a != b]
        assert len(diffs) == 1
        return diffs[0]

    site = position("y")
    actual = original.copy()
    actual[site] = mask
    if not extract:
        hide = r["designated"] if view == 1 else 1 - r["designated"]
        actual[position(("r", "s")[hide])] = mask
    return actual, site, c, physical


def overlap(rows, prior):
    def signature(r, v):
        return (
            r["domain"],
            r["template"],
            tuple(r["names"]),
            r["designated"],
            r["s"],
            r["e"] if v == "A" else r["d"],
        )

    result = {}
    for kind in ("A", "B", "pair"):

        def sig(r, kind=kind):
            return (signature(r, "A"), signature(r, "B")) if kind == "pair" else signature(r, kind)

        old = {sig(r) for r in prior}
        result[kind] = sum(sig(r) in old for r in rows)
    return result


def check_data(raw):
    rows, ext = raw["natural"], raw["extraction"]
    pairs = pair_splits()
    allowed = {frozenset(NAMES[i] for i in pair) for pair in pairs["test"]}
    train = {frozenset(NAMES[i] for i in pair) for pair in pairs["train"]}
    assert train.isdisjoint(allowed)
    assert all(frozenset(r["names"]) in allowed for r in rows + ext)
    assert len({r["id"] for r in rows + ext}) == len(rows) + len(ext)
    # All fields can be recovered from the original finite-channel generator.
    from .public_data import templated

    tk, mask = get_tokenizer(ROOT / "results/pretrained-assets", "mdlm")
    original = templated(len(rows), "test", [2, 3], tk, mask, 896041)
    for r, o in zip(rows, original, strict=True):
        assert all(r[k] == o[k] for k in ("y", "id", "template", "domain"))
        a, b, cf = o["x"]
        (k,) = [i for i, (v, w) in enumerate(zip(a, cf)) if v != w]
        assert tk.decode([a[k]]).strip() == r["names"][r["designated"]]
        assert r["s"] == np.argmax(o["q"][1])
        assert o["c"][r["e"]] == next(v for v, w in zip(a, b) if v != w and v != mask)
        assert o["c"][r["d"]] == next(w for v, w in zip(a, b) if v != w and w != mask)
    assert all(r["d"] != r["e"] for r in ext)
    for dom in range(3):
        for discord in (False, True):
            group = [r for r in rows if r["domain"] == dom and (r["s"] != r["e"]) == discord]
            counts = np.bincount([r["new_family"] for r in group], minlength=len(NEW))
            assert counts.max() - counts.min() <= 1
    with gzip.open(V1 / "mdlm/legacy/data.json.gz", "rt") as f:
        prior = json.load(f)["test_base"]
    old_train_and_test = set()
    from .public_data import FORMATS
    from .template_controls_data import (
        EXTRACTION_FORMATS,
        MINIMAL_FORMATS,
        RULE_PREAMBLE,
    )

    old_train_and_test.update((*FORMATS, *MINIMAL_FORMATS, *EXTRACTION_FORMATS))
    old_train_and_test.update(RULE_PREAMBLE + " " + f for f in MINIMAL_FORMATS)
    fresh = [
        prompt("new", arm, i, arm == "extract")
        for i in range(len(NEW))
        for arm in (*ARMS, "extract")
    ]
    assert len(set(fresh)) == 24 and not old_train_and_test.intersection(fresh)
    # Analytic unit check on rotated label coordinates, including a conflict and an agreement.
    examples = [{"s": 1, "e": 0, "d": 0}, {"s": 2, "e": 2, "d": 1}]
    for blind in (False, True):
        lp = np.empty((2, 4, 3, 3, 4))
        for i, r in enumerate(examples):
            for shift in range(4):
                weak = np.full(4, 1 / 12)
                weak[(r["s"] + shift) % 4] = 0.75
                for view, rel in enumerate((0.95, 0.25, 0.25)):
                    visible = (r["d" if view == 1 else "e"] + shift) % 4
                    channel = 0.60 if blind else rel
                    likelihood = np.full(4, (1 - channel) / 3)
                    likelihood[visible] = channel
                    post = weak * likelihood
                    lp[i, shift, view] = np.log(post / post.sum())
        check = arrays(lp, examples)
        np.testing.assert_allclose(check["role"], [0 if blind else np.log(57), np.nan], atol=1e-10)
        for k in ("blind_a", "blind_b") if blind else ("kl_a", "kl_b"):
            np.testing.assert_allclose(check[k], 0, atol=1e-10)
    return {
        "oracle_controls_passed": True,
        "natural": len(rows),
        "discordant": sum(r["s"] != r["e"] for r in rows),
        "extract": len(ext),
        "heldout_name_pairs": len(allowed),
        "new_distinct_prompt_strings": len(set(fresh)),
        "old_surface_overlap_with_v1_512": overlap(rows, prior),
    }


@torch.inference_mode()
def audit_model(out, kind, raw, smoke):
    tk, mask = get_tokenizer(ROOT / "results/pretrained-assets", kind)
    weights, paths = assets_and_adapters(kind)
    net = Denoiser(kind, weights, "cpu")
    ads = []
    for path in paths:
        ad = Adapter()
        ad.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        ads.append(ad.eval())
    checks = 0
    worst = 0.0
    for panel in ("old", "new"):
        familykey = "template" if panel == "old" else "new_family"
        for family in families(panel):
            for arm in (*ARMS, "extract"):
                ex = arm == "extract"
                source = raw["extraction" if ex else "natural"]
                path = out / kind / f"{panel}-{family}-{arm}.npz"
                with np.load(path) as z:
                    idx, lp = z["ids"], z["lp"]
                    assert 0 < int(z["unique"]) <= len(idx) * (2 if ex else 12)
                expected = np.flatnonzero([r[familykey] == family for r in source])
                assert np.array_equal(idx, expected[:3] if smoke else expected)
                assert np.allclose(np.logaddexp.reduce(lp.astype(float), axis=-1), 0, atol=1e-5)
                ridx = (13 * family + 7) % len(idx)
                r = source[idx[ridx]]
                text = prompt(panel, arm, family, ex)
                states = ads if ex else ads[ARMS.index(arm) * 3 : ARMS.index(arm) * 3 + 3]
                shift = 0 if ex else (family + 1) % 4
                seqs = []
                for view in range(2 if ex else 3):
                    seq, site, c, _ = independent_seq(tk, mask, r, text, shift, view, ex)
                    seqs.append(seq)
                assert sum(a != b for a, b in zip(seqs[0], seqs[-1], strict=True)) == 1
                x = torch.tensor(seqs)
                h = net.hidden(x, stop=11)
                for j, ad in enumerate(states):
                    full = net.decode(net.block(h, 11, adapter=ad)[:, site - int(not net.md)])
                    logp = full[:, c].double().log_softmax(-1).numpy()
                    err = float(abs(logp - lp[ridx, shift, :, j]).max())
                    assert err < 0.001, (path, r["id"], j, err)
                    worst = max(err, worst)
                    checks += len(seqs)
                if not ex:
                    # Compare all four rotations and all seeds against the pre-existing v1 scorer.
                    calculated = arrays(lp[ridx : ridx + 1], [r])
                    theoretical = []
                    for k in range(4):
                        xx, yy, cc, _ = zip(
                            *(independent_seq(tk, mask, r, text, k, v, False) for v in range(3))
                        )
                        s = (r["s"] + k) % 4
                        e = (r["e"] + k) % 4
                        bq = np.full(4, 0.25 / 3)
                        bq[s] = 0.75
                        likelihood = np.full(4, 0.05 / 3)
                        likelihood[e] = 0.95
                        aq = bq * likelihood
                        aq /= aq.sum()
                        row = {
                            "id": r["id"],
                            "domain": r["domain"],
                            "template": family,
                            "x": xx,
                            "index": yy[0],
                            "y": (r["y"] + k) % 4,
                            "c": cc[0],
                            "q": [aq, bq, bq],
                        }
                        for j in range(3):
                            theoretical.append(
                                inference_metrics([row], lp[ridx : ridx + 1, k, :, j])
                            )
                    for ours, theirs in (
                        ("kl_a", "kl_a"),
                        ("kl_b", "kl_b"),
                        ("blind_a", "blind_kl_a"),
                        ("blind_b", "blind_kl_b"),
                        ("tv", "role_tv"),
                        ("role", "role_logodds"),
                    ):
                        v = np.array([v[theirs][0] for v in theoretical], float).mean()
                        np.testing.assert_allclose(
                            calculated[ours][0], v, atol=1e-8, equal_nan=True
                        )
    return {"cpu_vectors": checks, "max_abs_log_probability_error": worst}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    out = p.parse_args().out
    torch.set_num_threads(4)
    assert json.loads((out / "completed.json").read_text())["input_manifest"] == digest(
        out / "locked.json"
    )
    lock = json.loads((out / "locked.json").read_text())
    for key in ("files", "weights"):
        for f, expected in lock[key].items():
            assert digest(ROOT / f) == expected, f
    raw = json.loads((out / "records.json").read_text())
    result = {
        "data": check_data(raw),
        "models": {m: audit_model(out, m, raw, lock["smoke"]) for m in MODELS},
    }
    atomic_json(out / "verification.json", result)
    print(json.dumps(result))
