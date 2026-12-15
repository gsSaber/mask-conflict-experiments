"""Counterfactual text records and fixed-filter natural copy cloze."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from .text_data import pair_splits

NAMES = [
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


DOMAINS = (
    ("color", ("red", "blue", "green", "white")),
    ("animal", ("cat", "dog", "horse", "rabbit")),
    ("city", ("Paris", "London", "Rome", "Berlin")),
)
FORMATS = (
    "The usual {k} is{p}. {a} reported{r}. {b} reported{s}. Trust {q}. The {k} is{y}.",
    "Default {k}:{p}. {a} says{r}; {b} says{s}. Use the report from {q}. Answer:{y}.",
    "Only {q} is reliable. {a} chose{r} and {b} chose{s}. Normally the {k} is{p}. This time the {k} is{y}.",
    "First report, {a}:{r}. Second report, {b}:{s}. The usual {k} is{p}, but only {q} should be believed. Final {k}:{y}.",
)


def get_tokenizer(assets, kind):
    tk = Tokenizer.from_file(str(assets / kind / "tokenizer.json"))
    if kind == "mdlm":
        mask = 50257
    else:
        choices = tk.encode("------------", add_special_tokens=False).ids
        if len(choices) != 1:
            raise ValueError(choices)
        mask = choices[0]
    return tk, mask


def templated(n, split, templates, tk, mask, seed, reliability=0.95):
    rng = np.random.default_rng(seed)
    pairs = pair_splits()[split]

    def sample(i):
        domain = int(rng.integers(len(DOMAINS)))
        k, vs = DOMAINS[domain]
        y = int(rng.integers(4))

        def signal(p):
            return y if rng.random() < p else (y + int(rng.integers(1, 4))) % 4

        prior, evidence, nuisance = (
            signal(0.75),
            signal(reliability),
            int(rng.integers(4)),
        )
        a, b = (NAMES[j] for j in pairs[int(rng.integers(len(pairs)))])
        if rng.integers(2):
            a, b = b, a
        t = int(rng.choice(templates))
        swap = bool(rng.integers(2))
        q = b if swap else a
        if swap:
            report, report2 = nuisance, evidence
        else:
            report, report2 = evidence, nuisance

        def render(r, s, yv, query):
            return FORMATS[t].format(
                k=k, p=" " + vs[prior], a=a, b=b, r=r, s=s, q=query, y=yv
            )

        def encode(sentence):
            return [50256] + tk.encode(sentence, add_special_tokens=False).ids

        reference = encode(render(" " + vs[report], " " + vs[report2], " " + vs[y], q))

        def index(r, s, yv, query=q):
            probe = encode(render(r, s, yv, query))
            ix = [j for j, (u, v) in enumerate(zip(reference, probe)) if u != v]
            if len(ix) != 1 or len(reference) != len(probe):
                raise ValueError((render(r, s, yv, query), ix))
            return ix[0]

        r_pos = index(" " + vs[(report + 1) % 4], " " + vs[report2], " " + vs[y])
        s_pos = index(" " + vs[report], " " + vs[(report2 + 1) % 4], " " + vs[y])
        y_pos = index(" " + vs[report], " " + vs[report2], " " + vs[(y + 1) % 4])
        candidates = [tk.encode(" " + v, add_special_tokens=False).ids for v in vs]
        if [len(c) for c in candidates] != [1] * 4:
            raise ValueError(vs)
        c = [x[0] for x in candidates]
        if reference[y_pos] != c[y] or mask in reference:
            raise ValueError("Invalid target / mask")
        e_pos, d_pos = (s_pos, r_pos) if swap else (r_pos, s_pos)
        xa, xb = reference.copy(), reference.copy()
        xa[d_pos] = xa[y_pos] = xb[e_pos] = xb[y_pos] = mask
        cf = encode(
            render(" " + vs[report], " " + vs[report2], " " + vs[y], a if swap else b)
        )
        if (
            len(cf) != len(reference)
            or cf[y_pos] != c[y]
            or sum(a != b for a, b in zip(cf, reference)) != 1
        ):
            raise ValueError("Counterfactual tokenization drift")
        cf[d_pos] = cf[y_pos] = mask
        qa = np.full(4, 0.25 / 3)
        qa[prior] = 0.75
        qb = qa.copy()
        qa *= np.array(
            [reliability if u == evidence else (1 - reliability) / 3 for u in range(4)]
        )
        qa /= qa.sum()
        return {
            "x": [xa, xb, cf],
            "index": y_pos,
            "y": y,
            "c": c,
            "q": [qa.tolist(), qb.tolist(), qb.tolist()],
            "id": f"{split}:{seed}:{i}",
            "template": t,
            "domain": domain,
        }

    return [sample(i) for i in range(n)]


LAMBADA_SHA = "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226"


def natural(path: Path, tk, mask):
    with path.open("rb") as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != LAMBADA_SHA:
        raise ValueError("Unexpected LAMBADA file hash")
    result, seen = [], set()
    for lineno, line in enumerate(raw.splitlines(), 1):
        text = json.loads(line)["text"].strip()
        if text in seen:
            continue
        seen.add(text)
        match = re.search(r" ([A-Za-z]+)$", text)
        if not match:
            continue
        ids = tk.encode(text, add_special_tokens=False).ids
        term = tk.encode(match[0], add_special_tokens=False).ids
        if len(term) != 1 or len(ids) < 15 or ids[-1] != term[0] or mask in ids:
            continue
        ids = [50256] + ids[-127:]
        j, y = len(ids) - 1, ids[-1]
        prev = [i for i, t in enumerate(ids[:-1]) if t == y]
        if len(prev) != 1:
            continue
        e = prev[0]
        # Same token category and local span; this does not certify irrelevance.
        nearby = sorted(
            (
                i
                for i, t in enumerate(ids[:j])
                if i != e
                and abs(i - e) <= 6
                and re.fullmatch(r" [A-Za-z]+", tk.decode([t]))
            ),
            key=lambda i: (abs(i - e), i),
        )
        if len(nearby) < 2:
            continue
        # Resolve equal distances deterministically from the passage alone.
        if (
            abs(e - nearby[0]) == abs(e - nearby[1])
            and int(hashlib.sha256(text.encode()).hexdigest(), 16) % 2
        ):
            nearby[0], nearby[1] = nearby[1], nearby[0]
        xs = [ids.copy() for _ in range(3)]
        for x, i in zip(xs, (nearby[0], e, nearby[1]), strict=True):
            x[i] = x[j] = mask
        result.append(
            {
                "x": xs,
                "index": j,
                "y": y,
                "line": lineno,
                "id": hashlib.sha256(text.encode()).hexdigest(),
                "masked_context": [nearby[0], e, nearby[1]],
            }
        )
    return sorted(result, key=lambda r: r["id"])
