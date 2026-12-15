"""Model-independent source-page splits for expanded non-copy natural QA."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .annotated_evidence import enc
from .qwen_mdlm import get_qwen_tokens

WORD_LABEL = re.compile(r"\b(?:yes|no)\b", re.I)


def source_records(path):
    rows = pq.read_table(path).to_pylist()
    for r in sorted(rows, key=lambda x: hashlib.sha256(x["id"].encode()).hexdigest()):
        if r["answer"].lower().strip() not in ("no", "yes") or WORD_LABEL.search(r["question"]):
            continue
        annotated = r["supporting_facts"]
        facts = list(zip(annotated["title"], annotated["sent_id"], strict=True))
        titles = sorted({t for t, _ in facts})
        if len(titles) != 2:
            continue
        ctx = dict(zip(r["context"]["title"], r["context"]["sentences"], strict=True))
        try:
            evidence = [" ".join(ctx[t][i].strip() for i in sorted({i for t0, i in facts if t0 == t}))
                        for t in titles]
        except (IndexError, KeyError):
            continue
        if any(WORD_LABEL.search(s) for s in evidence):
            continue
        options = []
        for t in sorted(ctx):
            if t in titles:
                continue
            good = sorted((s.strip() for s in ctx[t] if 100 <= len(s.strip()) <= 650
                           and not WORD_LABEL.search(s)), key=lambda s: (-len(s), s))
            if good:
                options.append((t, good[0]))
        if len(options) < 2:
            continue
        rng = np.random.default_rng(int(hashlib.sha256(r["id"].encode()).hexdigest()[:16], 16))
        order = rng.permutation(4).tolist()
        if rng.integers(2):
            evidence.reverse()
        yield {"id": r["id"], "titles": titles, "question": r["question"],
               "label": int(r["answer"].lower().strip() == "yes"), "support": evidence,
               "distractors": options, "order": order}


def tokenize_record(row, tk, mask):
    evid = [enc(tk, " " + s) for s in row["support"]]
    m = len(evid[0])
    if not 8 <= m <= 80 or len(evid[1]) > 110:
        return None
    distractors = [(name, enc(tk, " " + s)) for name, s in row["distractors"]]
    good = [(name, ids[:m]) for name, ids in distractors if len(ids) >= m]
    if len(good) < 2:
        return None
    # A fixed hash chooses the first of two matching controls, never using predictions.
    offset = int(hashlib.sha256(row["id"].encode()).hexdigest(), 16) % len(good)
    good = good[offset:] + good[:offset]
    pieces = evid + [ids for _, ids in good[:2]]
    common = []
    spans = {}
    for i in row["order"]:
        common += enc(tk, "\n")
        left = len(common)
        common += pieces[i]
        spans[i] = [left, len(common)]
    candidates = [enc(tk, " " + s) for s in ("no", "yes")]
    if any(len(c) != 1 for c in candidates):
        raise ValueError("Expected one-token answer candidates")
    candidates = [c[0] for c in candidates]
    variants = []
    for style in (0, 1):
        prompt = ("Read the passages and answer the question with exactly one word.\nPassages:"
                  if style == 0 else
                  "Decide whether the statement in the question is true using only these facts. "
                  "Give a one-word answer.\nFacts:")
        pre = enc(tk, "<|im_start|>user\n" + prompt)
        suffix = enc(tk, "\nQuestion: " + row["question"]
                     + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:")
        clean = pre + common + suffix + [candidates[row["label"]]]
        if len(clean) > 384 or mask in clean or set(candidates) & set(clean[:-1]):
            return None
        pos = {str(k): [a+len(pre), b+len(pre)] for k, (a,b) in spans.items()}
        variants.append({"clean": clean, "spans": pos, "answer": len(clean)-1})
    return {"id": row["id"], "titles": row["titles"], "label": row["label"],
            "candidates": candidates, "variants": variants}


def old_titles(results):
    file = results / "review-evidence" / "qwen-data.json"
    d = json.loads(file.read_text())
    return {title for records in d.values() for r in records for title in r["titles"]}


def split_balanced(pool, limit, forbidden):
    chosen = []
    count = [0, 0]
    used = set(forbidden)
    for r in pool:
        c = r["label"]
        if count[c] < limit//2 and not used.intersection(r["titles"]):
            chosen.append(r)
            count[c] += 1
            used.update(r["titles"])
    n = min(count)
    chosen = [
        r for c in (0,1) for r in [r for r in chosen if r["label"] == c][:n]]
    return chosen, {t for r in chosen for t in r["titles"]}


def build(assets, results):
    tk, mask = get_qwen_tokens(assets)
    dev = [x for r in source_records(assets/"hotpot"/"dev.parquet")
           if (x := tokenize_record(r, tk, mask)) is not None]
    old = old_titles(results)
    test, test_titles = split_balanced(dev, 256, old)
    train = []
    for file in sorted((assets/"hotpot").glob("train-*.parquet")):
        train += [x for r in source_records(file) if (x := tokenize_record(r, tk, mask)) is not None]
    val, val_titles = split_balanced(train, 128, old | test_titles)
    training, tr_titles = split_balanced(train, 1024, old | test_titles | val_titles)
    if min(len(test), len(val)) < 64 or len(training) < 256:
        raise ValueError({"train": len(training), "val": len(val), "test": len(test),
                          "eligible_dev": len(dev), "eligible_train": len(train)})
    output = {"train": training, "val": val, "test": test}
    return output, {"eligible_dev": len(dev), "eligible_train": len(train),
                    "old_pages_excluded": len(old), "sizes": {k: len(v) for k,v in output.items()}}


def eval_input(record, style, condition, mask):
    var = record["variants"][style]
    ids = var["clean"].copy()
    ids[var["answer"]] = mask
    for name in {"A": ["2"], "B": ["0"], "C": ["3"], "full": [], "none": ["0","1"]}[condition]:
        start, stop = var["spans"][name]
        ids[start:stop] = [mask]*(stop-start)
    return ids
