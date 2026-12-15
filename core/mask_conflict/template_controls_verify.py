"""Audit paired prompts against archived inputs and independent finite-channel calculations."""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .public_data import get_tokenizer
from .template_controls_data import build_arms, extraction_rows, permute_row

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {
    "train": (1536, "train", [0, 1], 737),
    "probe": (192, "probe", [2, 3], 738),
    "test": (384, "test", [2, 3], 739),
    "seen": (384, "test", [0, 1], 740),
}
DOMAINS = (
    ("red", "blue", "green", "white"),
    ("cat", "dog", "horse", "rabbit"),
    ("Paris", "London", "Rome", "Berlin"),
)
REPORTERS = [
    "Alice",
    "Bob",
    "Carol",
    "Dave",
    "Emma",
    "Frank",
    "Grace",
    "Henry",
    "Iris",
    "Jack",
    "Kevin",
    "Laura",
    "Mark",
    "Nina",
    "Oscar",
    "Paul",
    "Quinn",
    "Rose",
    "Sam",
    "Tom",
]
NAME = "|".join(REPORTERS)
VALUE = "|".join(itertools.chain.from_iterable(DOMAINS))
CLASSES = range(4)


def channel_weights(weak, visible, reliability):
    """Integer joint masses for Y given S,V: accuracies 3/4 and reliability/100."""
    weak_weights = [9 if y == weak else 1 for y in CLASSES]
    weights = [
        weak_weights[y] * (3 * reliability if visible == y else 100 - reliability) for y in CLASSES
    ]
    return np.array(weights, dtype=np.float64) / sum(weights)


def difference(first, second):
    return [i for i, (a, b) in enumerate(zip(first, second, strict=True)) if a != b]


def decoded(tokenizer, ids):
    assert ids[0] == 50256
    return tokenizer.decode(ids[1:], skip_special_tokens=False)


def decode_candidate_words(tokenizer, row):
    words = DOMAINS[row["domain"]]
    assert [tokenizer.decode([idx], skip_special_tokens=False) for idx in row["c"]] == [
        " " + word for word in words
    ], row["id"]
    return words


def decode_reports(text):
    pattern = rf"\b({NAME})\b(?: reported| reports| says| chose|:)\s+({VALUE})\b"
    return re.findall(pattern, text)


def check_record(row, tokenizer, mask):
    """Recover channel values and designated name from input tokens, before using metadata."""
    a, b, cf = row["x"]
    target = row["index"]
    words = decode_candidate_words(tokenizer, row)
    for view in (a, b, cf):
        assert view.count(mask) == 2 and view[target] == mask, row["id"]
    changed = difference(a, b)
    assert len(changed) == 2, row["id"]
    (e_pos,) = (i for i in changed if b[i] == mask)
    (d_pos,) = (i for i in changed if a[i] == mask)
    (name_pos,) = difference(a, cf)
    names_changed = tuple(tokenizer.decode([view[name_pos]]).strip() for view in (a, cf))
    assert len(set(names_changed)) == 2 and set(names_changed) <= set(REPORTERS), row["id"]

    complete = a.copy()
    complete[d_pos] = b[d_pos]
    complete[target] = row["c"][row["y"]]
    text = decoded(tokenizer, complete)
    assert text.endswith(" " + words[row["y"]] + "."), (row["id"], text)
    reports = decode_reports(text)
    assert len(reports) == 2 and {n for n, _ in reports} == set(names_changed), (row["id"], text)
    assert [n for n, _ in reports] == list(row["names"]), row["id"]
    e, d = (row["c"].index(complete[i]) for i in (e_pos, d_pos))
    assert dict(reports)[names_changed[0]] == words[e], (row["id"], text)
    assert dict(reports)[names_changed[1]] == words[d], (row["id"], text)
    # Equal report values cannot identify the designated slot from values alone.
    report_positions = sorted((e_pos, d_pos))
    assert row["names"][report_positions.index(e_pos)] == names_changed[0], row["id"]
    assert row["names"][row["designated"]] == names_changed[0], row["id"]
    (weak_pos,) = (
        i for i, value in enumerate(a) if i not in (target, e_pos, d_pos) and value in row["c"]
    )
    s = row["c"].index(a[weak_pos])
    assert (s, e, d) == (row["s"], row["e"], row["d"]), row["id"]
    assert target > max(e_pos, d_pos, name_pos, weak_pos), row["id"]
    qa = channel_weights(s, e, 95)
    qb = channel_weights(s, d, 25)
    qcf = channel_weights(s, e, 25)
    np.testing.assert_allclose(row["q"], [qa, qb, qcf], atol=1e-12, rtol=0)
    if s != e:
        role_logodds = math.log(qa[e] / qa[s]) - math.log(qcf[e] / qcf[s])
        assert abs(role_logodds - math.log(57)) < 1e-12, row["id"]
    return tuple(sorted(names_changed))


def check_shift(original, permuted, shift, mask):
    """Check each input coordinate; mask, identities, order and readout site must stay fixed."""
    unchanged = ("index", "c", "domain", "template", "names", "designated")
    assert all(original[k] == permuted[k] for k in unchanged), original["id"]
    assert permuted["id"] == original["id"] and permuted["shift"] == shift, original["id"]
    assert all(permuted[k] == (original[k] + shift) % 4 for k in ("y", "s", "e", "d")), original[
        "id"
    ]
    candidate = original["c"]
    assert mask not in candidate and len(set(candidate)) == 4
    rotate = {value: candidate[(i + shift) % 4] for i, value in enumerate(candidate)}
    for before, after in zip(original["x"], permuted["x"], strict=True):
        assert [rotate.get(x, x) for x in before] == after, original["id"]
    np.testing.assert_allclose(
        permuted["q"], np.roll(original["q"], shift, axis=-1), atol=1e-12, rtol=0
    )


def schedules():
    result = {}
    for seed in (11, 22, 33):
        result[str(seed)] = {}
        for stage, steps, stream in (("shared", 160, seed), ("continuation", 100, seed + 81)):
            rng = np.random.default_rng(stream)
            indices = np.stack([rng.integers(1536, size=16) for _ in range(steps)])
            result[str(seed)][stage] = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
    return result


def check_extraction(rows, tokenizer, mask):
    groups = Counter()
    name_pairs = set()
    for row in rows:
        a, b = row["x"]
        ix = row["index"]
        assert a.count(mask) == b.count(mask) == 1 and a[ix] == b[ix] == mask, row["id"]
        (query_ix,) = difference(a, b)
        assert query_ix < ix
        words = decode_candidate_words(tokenizer, row)
        parsed = []
        for sequence, gold in zip((a, b), row["targets"], strict=True):
            filled = sequence.copy()
            filled[ix] = row["c"][gold]
            sentence = decoded(tokenizer, filled)
            assert sentence.endswith(" " + words[gold] + "."), (row["id"], sentence)
            reports = decode_reports(sentence)
            assert len(reports) == 2, (row["id"], sentence)
            query = tokenizer.decode([sequence[query_ix]]).strip()
            assert query in dict(reports) and dict(reports)[query] == words[gold], (
                row["id"],
                sentence,
                gold,
            )
            assert [name for name, _ in reports] == list(row["names"]), row["id"]
            assert set(row["names"]) <= set(REPORTERS)
            parsed.append((reports, query))
        assert parsed[0][0] == parsed[1][0] and [p[1] for p in parsed] == list(row["names"]), row[
            "id"
        ]
        # An order-only predictor is exactly 1/2 correct per question, never both right.
        by_position = [words.index(word) for _, word in parsed[0][0]]
        assert row["targets"][0] != row["targets"][1] and list(row["targets"]) == by_position, row[
            "id"
        ]
        name_pairs.add(tuple(sorted(row["names"])))
        groups[str(row["template"])] += 1
    return groups, name_pairs


def oracle_controls():
    s, v = 1, 0
    aware = channel_weights(s, v, 95)
    swapped = channel_weights(s, v, 25)
    blind = channel_weights(s, v, 60)
    flip = math.log(aware[v] / aware[s]) - math.log(swapped[v] / swapped[s])
    np.testing.assert_allclose(aware, [57 / 68, 9 / 68, 1 / 68, 1 / 68], atol=1e-14)
    np.testing.assert_allclose(blind, [9 / 31, 18 / 31, 2 / 31, 2 / 31], atol=1e-14)
    assert math.isclose(flip, math.log(57))
    return {
        "discordant_aware_A_CF_visible_value_probability": [aware[v], swapped[v]],
        "discordant_blind_A_CF_visible_value_probability": [blind[v], blind[v]],
        "discordant_aware_role_logodds": flip,
        "discordant_blind_role_logodds": 0.0,
        "extraction_aware_both_correct": 1.0,
        "extraction_first_report_only_both_correct": 0.0,
        "extraction_first_report_only_single_accuracy": 0.5,
    }


def check_preamble(minimal, rules, tokenizer, mask):
    domain = ("color", "animal", "city")[minimal["domain"]]
    expected = (
        f"Each trial has one fixed {domain}. The preliminary reading and the designated report "
        f"are noisy readings of the true {domain}. The other report is a random guess."
    )
    for short, long in zip(minimal["x"], rules["x"], strict=True):
        # Replace masks with the same harmless printable candidate in both tokenizers.
        printable = minimal["c"][0]
        short_text = decoded(tokenizer, [printable if v == mask else v for v in short])
        long_text = decoded(tokenizer, [printable if v == mask else v for v in long])
        assert long_text.startswith(expected), (rules["id"], long_text)
        assert long_text[len(expected) :].strip() == short_text, (rules["id"], long_text)


def verify_model(root, kind):
    tokenizer, mask = get_tokenizer(root / "results/pretrained-assets", kind)
    path = root / f"results/round3-{kind}/synthetic-data.json"
    raw = path.read_bytes()
    archive = json.loads(raw)
    checks = {
        "archive_sha256": hashlib.sha256(raw).hexdigest(),
        "archive_legacy_exact": {},
        "audit_rows_by_split_per_arm": {},
    }
    pairs = {}
    for key, (n, split, templates, seed) in {
        **SPLITS,
        "fresh": (512, "test", [2, 3], 896031),
    }.items():
        arms = build_arms(n, split, templates, tokenizer, mask, seed)
        assert set(arms) == {"legacy", "minimal", "rules"}
        assert all(
            len(group) == n and len({r["id"] for r in group}) == n for group in arms.values()
        )
        if key in archive:
            for old, new in zip(archive[key], arms["legacy"], strict=True):
                assert {field: new[field] for field in old} == old, (kind, key, old["id"])
            checks["archive_legacy_exact"][key] = n
        pairs[key] = set()
        joint, labels = Counter(), Counter()
        for group in zip(arms["legacy"], arms["minimal"], arms["rules"], strict=True):
            original, minimal, rules = group
            check_preamble(minimal, rules, tokenizer, mask)
            for row in group:
                for field in (
                    "id",
                    "template",
                    "domain",
                    "s",
                    "e",
                    "d",
                    "y",
                    "c",
                    "q",
                    "names",
                    "designated",
                ):
                    assert row[field] == original[field], (row["id"], field)
                name_pair = check_record(row, tokenizer, mask)
                if key == "fresh":
                    for shift in range(4):
                        check_shift(row, permute_row(row, shift), shift, mask)
            pairs[key].add(name_pair)
            if key == "fresh":
                for shift in range(4):
                    rotated = permute_row(original, shift)
                    joint[int(rotated["s"] != rotated["e"])] += 1
                    labels[(rotated["domain"], rotated["y"])] += 1
        if key == "fresh":
            for domain in range(3):
                assert len({labels[domain, k] for k in CLASSES}) == 1 and labels[domain, 0] > 0
            checks["fresh_cyclic_orbits"] = {
                "latent": n,
                "rows_per_arm": 4 * n,
                "discordant_rows": joint[1],
            }
            # A fresh seed changes the independent draw, not the support of this finite grammar.
            historical = archive["test"]
            previous = [{tuple(r["x"][v]) for r in historical} for v in (0, 1)]
            previous_pairs = {tuple(tuple(x) for x in r["x"][:2]) for r in historical}
            checks["fresh_base_overlap_with_historical_test"] = {
                "A_context": sum(tuple(r["x"][0]) in previous[0] for r in arms["legacy"]),
                "B_context": sum(tuple(r["x"][1]) in previous[1] for r in arms["legacy"]),
                "both_contexts_same_historical_record": sum(
                    tuple(tuple(x) for x in r["x"][:2]) in previous_pairs for r in arms["legacy"]
                ),
            }
        checks["audit_rows_by_split_per_arm"][key] = n
    assert pairs["train"].isdisjoint(
        pairs["probe"] | pairs["test"] | pairs["seen"] | pairs["fresh"]
    )
    assert pairs["probe"].isdisjoint(pairs["test"] | pairs["fresh"])
    rows = extraction_rows(512, "test", [2, 3], tokenizer, mask, 896032)
    assert len(rows) == 512 and len({r["id"] for r in rows}) == 512
    extraction_templates, name_pairs = check_extraction(rows, tokenizer, mask)
    assert set(extraction_templates) == {"2", "3"} and not name_pairs & (
        pairs["train"] | pairs["probe"]
    )
    checks["extraction_pairs_by_template"] = dict(extraction_templates)
    # The formal extraction panel uses unseen layouts. Exercise the other two supported renderers separately.
    extra = extraction_rows(96, "train", [0, 1], tokenizer, mask, 896032)
    formats, _ = check_extraction(extra, tokenizer, mask)
    assert set(formats) == {"0", "1"}
    checks["additional_extraction_renderer_checks"] = dict(formats)
    return checks


def direct_probabilities(net, adapter, row, view):
    """Unpadded full forward. Select the candidate scores only after computing every logit."""
    import torch
    from torch.nn import functional as F

    ids = torch.tensor([row["x"][view]], dtype=torch.long)
    h = F.embedding(ids, net.embed)
    if net.kind == "diffugpt":
        h = h + net.position[: ids.shape[1]]
    for block in range(net.layers):
        h = net.block(h, block, adapter=adapter if block == net.layers - 1 else None)
    site = row["index"] if net.kind == "mdlm" else row["index"] - 1
    logits = net.decode(h[:, site])
    assert logits.ndim == 2 and logits.shape[1] >= 50257
    return logits[0, row["c"]].double().softmax(-1).numpy()


def forward_replay(root, run, kinds):
    import torch

    from .public_model import Adapter, Denoiser, digest

    if not (run / "completed.json").is_file():
        raise ValueError("Direct replay requires the completed full run")
    if json.loads((run / "locked.json").read_text())["smoke"]:
        raise ValueError("This selection of fixed records is for the full run")
    torch.set_num_threads(3)
    fixed = ((0, 0), (169, 1), (511, 3))
    summary = {
        "platform": "CPU FP32",
        "base_index_and_rotation": fixed,
        "extraction_pair_index": 0,
        "tolerance_log_probability": 0.003,
        "models": {},
    }
    with torch.inference_mode():
        for kind in kinds:
            checkpoint = root / "results/pretrained-assets" / kind / "model.safetensors"
            official = json.loads((root / f"results/round3-{kind}/model.json").read_text())
            assert digest(checkpoint) == official["weight_sha256"]
            net = Denoiser(kind, checkpoint, "cpu")
            results = {}
            for arm in ("legacy", "minimal", "rules"):
                folder = run / kind / arm
                with gzip.open(folder / "data.json.gz", "rt") as f:
                    data = json.load(f)
                test, extraction = data["test_base"], data["extraction"][0]
                assert len(test) == len(data["extraction"]) == 512
                stats = {}
                for state in ("base", "11", "22", "33"):
                    if state == "base":
                        adapter = None
                        reference = json.loads((folder / "base.json").read_text())
                    else:
                        adapter = Adapter().eval()
                        path = folder / f"{state}-joint.pt"
                        adapter.load_state_dict(
                            torch.load(path, map_location="cpu", weights_only=True)
                        )
                        reference = json.loads((folder / f"{state}.json").read_text())["branches"][
                            "joint"
                        ]
                    scores = reference["inference"]
                    observed, expected = [], []
                    for i, shift in fixed:
                        candidate_row = permute_row(test[i], shift)
                        offset = shift * len(test) + i
                        assert scores["id"][offset] == candidate_row["id"]
                        for v, key in enumerate(("probs_a", "probs_b", "probs_cf")):
                            observed.append(direct_probabilities(net, adapter, candidate_row, v))
                            expected.append(scores[key][offset])
                    assert extraction["id"] == reference["extraction"]["id"][0]
                    for v in (0, 1):
                        observed.append(direct_probabilities(net, adapter, extraction, v))
                        expected.append(reference["extraction"]["probs"][0][v])
                    observed, expected = np.asarray(observed), np.asarray(expected)
                    assert observed.shape == expected.shape == (11, 4)
                    probability_error = np.abs(observed - expected).max()
                    log_error = np.abs(np.log(observed) - np.log(expected)).max()
                    assert log_error < 0.003, (kind, arm, state, log_error)
                    stats[state] = {
                        "distributions": len(observed),
                        "max_abs_log_probability": float(log_error),
                        "max_abs_probability": float(probability_error),
                    }
                results[arm] = stats
            summary["models"][kind] = results
            del net
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--kind", choices=["mdlm", "diffugpt"], nargs="+", default=["mdlm", "diffugpt"]
    )
    parser.add_argument(
        "--forward-run",
        type=Path,
        help="Independently replay released-base and saved joint predictions from this completed run",
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Auditing requires Python assertions enabled")
    if args.forward_run:
        print(json.dumps(forward_replay(args.root, args.forward_run, args.kind), indent=2))
        return
    print(
        json.dumps(
            {
                "models": {kind: verify_model(args.root, kind) for kind in args.kind},
                "oracle_controls": oracle_controls(),
                "reference_schedule_sha256_int64_le": schedules(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
