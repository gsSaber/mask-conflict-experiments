"""Build document-disjoint masked QA pairs with controlled record attribution."""

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict, deque
from pathlib import Path

import pyarrow.parquet as pq

from .mixture_prediction import atomic_save

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/source-policy"
ASSETS = ROOT / "results/pretrained-assets"
SIZES = {"warm": 128, "train": 192, "diagnostic": 128, "test": 256}
ALIASES = {"warm": "ABCDEFGH", "train": "ABCDEFGH", "diagnostic": "IJKLMNOP", "test": "QRSTUVWX"}
YEAR = re.compile(r"\b(?:18|19|20)\d{2}\b")
BORN = re.compile(r"\(born\s+[^()]{0,32}?\b((?:18|19|20)\d{2})\)", re.I)


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalize(text):
    return " ".join(text.casefold().split())


def eligible_birth_year(text):
    phrases = [part for part in re.findall(r"\(([^()]*)\)", text) if part.lower().startswith("born ")]
    if len(phrases) != 1 or re.search(r"\b(?:died|death)\b|[–—]", phrases[0], re.I):
        return None
    numbers = re.findall(r"\b\d{4}\b", phrases[0])
    return numbers[0] if len(numbers) == 1 and YEAR.fullmatch(numbers[0]) else None


def extract(paths, prohibited, *, strict=True):
    by_title = {}
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["context"]):
            for context in batch.column(0).to_pylist():
                for title, sentences in zip(context["title"], context["sentences"], strict=True):
                    ident = normalize(title)
                    if ident in prohibited or ident in by_title or not sentences:
                        continue
                    text = " ".join(sentences[0].split())
                    if not (7 <= len(text.split()) <= 32 and len(text) <= 200):
                        continue
                    match = BORN.search(text)
                    if not match or YEAR.findall(text) != [match[1]] or not text.endswith("."):
                        continue
                    if strict and eligible_birth_year(text) != match[1]:
                        continue
                    person = normalize(text[:match.start()]).strip(" ,")
                    if not person:
                        continue
                    by_title[ident] = {"title": title, "text": text, "year": match[1], "person": person}
    return list(by_title.values())


def pair_documents(pool, size, split, used):
    candidates = deque(sorted(pool, key=lambda d: key("20261127|" + split + "|" + d["title"])))
    years = defaultdict(deque)
    for d in candidates:
        years[d["year"]].append(d)

    def available(d):
        return all(v not in used for v in (normalize(d["title"]), d["person"], normalize(d["text"])))

    def consume(d):
        used.update((normalize(d["title"]), d["person"], normalize(d["text"])))

    pairs = []
    rng = random.Random(83111 + list(SIZES).index(split))
    for i in range(size):
        agree = (i % 4 == 0)
        while candidates:
            a = candidates.popleft()
            if not available(a):
                continue
            consume(a)
            choices = years[a["year"]] if agree else candidates
            b = next((d for d in choices if available(d) and (d["year"] == a["year"]) == agree), None)
            if b is not None:
                consume(b)
                break
        else:
            raise ValueError(f"Insufficient distinct pages in {split}")
        aliases = rng.sample(list(ALIASES[split]), 2)
        first = int(rng.random() >= .75) if split in ("train", "warm") else (i // 4 + i % 4) % 2
        second = int(rng.random() >= .75)
        foil = str(int(a["year"]) + rng.choice((-4, -3, -2, 2, 3, 4)))
        pairs.append({"pages": [a,b], "aliases": aliases, "targets": [first,second], "agree": agree, "foil": foil})
    return pairs


def prepare():
    from .fetch_assets import ASSETS as pinned, checksum
    hotpot = ASSETS / "hotpot"
    for rel, _, expected in pinned:
        if rel.startswith("hotpot/"):
            assert checksum(ASSETS / rel) == expected
    # The original research manifest for small models can predate the two train shards.
    for n,h in [("train-00000.parquet","76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68"),("train-00001.parquet","713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f")]:
        assert checksum(hotpot/n) == h
    excluded = set()
    for path in ["remote-validation/dream7b/training-v2/data.json","remote-validation/illada8b/data.json","semantic-followup/data.json"]:
        data = json.loads((ROOT/"results"/path).read_text())
        groups = data.values() if isinstance(data, dict) else [data]
        excluded.update(normalize(t) for group in groups for q in group for t in q["titles"])
    train = extract(sorted(hotpot.glob("train-*.parquet")), excluded, strict=False)
    dev = extract([hotpot / "dev.parquet"], excluded, strict=False)
    used = set()
    splits = {s: pair_documents(train if s in ("warm", "train") else dev, n, s, used) for s,n in SIZES.items()}
    # Preserve all eligible records of the original draw, replacing only ambiguous dates.
    replacements = []
    for split, pairs in splits.items():
        pool = train if split in ("warm", "train") else dev
        for i, row in enumerate(pairs):
            for slot, old in enumerate(row["pages"]):
                if eligible_birth_year(old["text"]) == old["year"]:
                    continue
                prefix = f"repair-20261127|{split}|{i}|"
                other_year = row["pages"][1-slot]["year"]
                for candidate in sorted(pool, key=lambda d: key(prefix+d["title"])):
                    identifiers = (normalize(candidate["title"]),candidate["person"],normalize(candidate["text"]))
                    if any(v in used for v in identifiers) or eligible_birth_year(candidate["text"]) != candidate["year"]:
                        continue
                    if (other_year == candidate["year"]) != row["agree"]:
                        continue
                    used.update(identifiers)
                    row["pages"][slot] = candidate
                    replacements.append({"split":split,"pair":i,"slot":slot,"old":old["title"],"new":candidate["title"]})
                    break
                else:
                    raise ValueError("No eligible reserve for a defective date")
    docs = [p for pairs in splits.values() for r in pairs for p in r["pages"]]
    for field in ("title", "person", "text"):
        assert len(docs) == len({normalize(p[field]) for p in docs})
    atomic_save(OUT/"data.json", splits)
    atomic_save(OUT/"data-audit.json", {"counts":SIZES, "replacement_log":replacements, "n_pages":len(docs),"excluded_prior_titles":len(excluded),
                "document_sha256":hashlib.sha256((OUT/"data.json").read_bytes()).hexdigest(),
                "agreement_counts":{s:sum(r["agree"] for r in pairs) for s,pairs in splits.items()}})
    print("Verified document and subject disjointness:", len(docs), flush=True)


FORM = {
    "ordinary": "According to record {name}, was the person born in {year}? Answer yes or no.",
    "second": "Does record {name} say that the person's birth year is {year}? Answer yes or no.",
    "diagnostic": "Using only record {name}, is {year} the year of birth? Answer yes or no.",
    "test": "Consult record {name}. Is the stated birth year {year}? Give a yes or no answer.",
}


def examples(row, split):
    train = split in ("warm","train")
    forms = [("base","ordinary",0),("ordinary","second",1)] if train else [
        ("base",split,0),("swap",split,0)]
    if split == "train":
        forms += [("order","second",1),("swap","second",1)]
    if split == "diagnostic":
        forms += [("single",split,0)]
    out = []
    for change, wording, idx in forms:
        target = row["targets"][idx]
        pages = row["pages"]
        claims = [pages[target]["year"], row["foil"] if row["agree"] else pages[1-target]["year"]]
        source = row["aliases"][target]
        indices = [target] if change == "single" else [1,0] if change == "order" else [0,1]
        lines = [f"Record {row['aliases'][1-j if change == 'swap' else j]}: {pages[j]['text']}" for j in indices]
        answer_year = pages[1-target if change == "swap" else target]["year"]
        for year in claims:
            prompt = "\n".join(lines + [FORM[wording].format(name=source, year=year), "Answer:"])
            out.append((prompt, int(year == answer_year)))
    return out


if __name__ == "__main__":
    prepare()
