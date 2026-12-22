"""Reconstruct the frozen HotpotQA views from public IDs and original text."""

import hashlib
import json
import re

import numpy as np
import pyarrow.parquet as pq

WORD_LABEL = re.compile(r"\b(?:yes|no)\b", re.IGNORECASE)


# 根据 HotpotQA 的支持页面定位证据。过滤包含答案词的题干和材料，避免直接复制 yes/no。
def source_records(path):
    rows = pq.read_table(path).to_pylist()
    for r in sorted(rows, key=lambda x: hashlib.sha256(x["id"].encode()).hexdigest()):
        if r["answer"].lower().strip() not in ("no", "yes") or WORD_LABEL.search(
            r["question"]
        ):
            continue
        annotated = r["supporting_facts"]
        facts = list(zip(annotated["title"], annotated["sent_id"], strict=True))
        titles = sorted({t for t, _ in facts})
        if len(titles) != 2:
            continue
        ctx = dict(zip(r["context"]["title"], r["context"]["sentences"], strict=True))
        try:
            evidence = [
                " ".join(
                    ctx[t][i].strip() for i in sorted({i for t0, i in facts if t0 == t})
                )
                for t in titles
            ]
        except (IndexError, KeyError):
            continue
        if any(WORD_LABEL.search(s) for s in evidence):
            continue
        options = []
        for t in sorted(ctx):
            if t in titles:
                continue
            good = sorted(
                (
                    s.strip()
                    for s in ctx[t]
                    if 100 <= len(s.strip()) <= 650 and not WORD_LABEL.search(s)
                ),
                key=lambda s: (-len(s), s),
            )
            if good:
                options.append((t, good[0]))
        if len(options) < 2:
            continue
        rng = np.random.default_rng(
            int(hashlib.sha256(r["id"].encode()).hexdigest()[:16], 16)
        )
        order = rng.permutation(4).tolist()
        if rng.integers(2):
            evidence.reverse()
        yield {
            "id": r["id"],
            "titles": titles,
            "question": r["question"],
            "label": int(r["answer"].lower().strip() == "yes"),
            "support": evidence,
            "distractors": options,
            "order": order,
        }


def build_dream(r, tk, candidates):
    enc = lambda s: tk.encode(s, add_special_tokens=False)
    # Newlines belong to the preceding paragraph, so ':\n' / '.\n' merges
    # remain canonical instead of being concatenated from separate encodings.
    evidence = [enc(" " + s + "\n") for s in r["support"]]
    # 用支持段的实际词元数匹配干扰段。截断再编码时换行可能与标点合并，所以还要检查最终长度。
    m = len(evidence[0])
    good = []
    for _, s in r["distractors"]:
        ids = enc(" " + s)
        if len(ids) < m:
            continue
        for end in range(max(1, m - 3), min(len(ids), m + 2)):
            fragment = tk.decode(ids[:end], clean_up_tokenization_spaces=False) + "\n"
            control = enc(fragment)
            if len(control) == m:
                good.append(control)
                break
    if len(good) < 2:
        return None
    off = int(hashlib.sha256(r["id"].encode()).hexdigest(), 16) % len(good)
    good = good[off:] + good[:off]
    common = []
    spans = {}
    for i in r["order"]:
        left = len(common)
        common += (evidence + good[:2])[i]
        spans[str(i)] = [left, len(common)]
    variants = []
    # 两种措辞使用同样的证据、干扰段和排列，分别记录每个片段在完整提示词中的位置。
    for prompt in [
        "Read the passages and answer the question with exactly one lowercase word: yes or no.\nPassages:",
        "Use the facts below to answer the question. Reply with exactly one lowercase word: yes or no.\nFacts:",
    ]:
        sentinel = "__RESEARCH_CONTEXT__"
        chat = tk.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": prompt + "\n" + sentinel + "Question: " + r["question"],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        pre, suffix = chat.split(sentinel)
        prefix = enc(pre)
        clean = prefix + common + enc(suffix) + [candidates[r["label"]]]
        if (
            len(clean) > 512
            or enc(
                tk.decode(
                    clean, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
            )
            != clean
        ):
            return None
        variants.append(
            {
                "clean": clean,
                "answer": len(clean) - 1,
                "spans": {
                    k: [a + len(prefix), b + len(prefix)] for k, (a, b) in spans.items()
                },
            }
        )
    return {
        "id": r["id"],
        "titles": r["titles"],
        "label": r["label"],
        "candidates": candidates,
        "variants": variants,
    }


def build_illada(r, tk, candidates):
    def enc(text):
        return tk.encode(text, add_special_tokens=False).ids

    evid = [enc(" " + s) for s in r["support"]]
    m = len(evid[0])
    good = [enc(" " + s)[:m] for _, s in r["distractors"] if len(enc(" " + s)) >= m]
    if len(good) < 2:
        return None
    offset = int(hashlib.sha256(r["id"].encode()).hexdigest(), 16) % len(good)
    good = good[offset:] + good[:offset]
    common = []
    spans = {}
    for i in r["order"]:
        common += enc("\n")
        left = len(common)
        common += (evid + good[:2])[i]
        spans[str(i)] = [left, len(common)]
    variants = []
    prompts = [
        "Read the passages and answer the question with exactly one lowercase word: yes or no.\nPassages:",
        "Use the facts below to answer the question. Reply with exactly one lowercase word: yes or no.\nFacts:",
    ]
    for prompt in prompts:
        pre = enc("<[BOS]>user\n" + prompt)
        suffix = enc("\nQuestion: " + r["question"] + "<[EOS]><[BOS]>assistant\n")
        clean = pre + common + suffix + [candidates[r["label"]]]
        if len(clean) > 512:
            return None
        if enc(tk.decode(clean, skip_special_tokens=False)) != clean:
            return None
        variants.append(
            {
                "clean": clean,
                "answer": len(clean) - 1,
                "spans": {
                    k: [a + len(pre), b + len(pre)] for k, (a, b) in spans.items()
                },
            }
        )
    return {
        "id": r["id"],
        "titles": r["titles"],
        "label": r["label"],
        "candidates": candidates,
        "variants": variants,
    }


def prepare(kind, weights, assets, run, manifests):
    from tokenizers import Tokenizer

    if kind == "dream":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            weights, local_files_only=True, trust_remote_code=True
        )
        encode = lambda word: tokenizer.encode(word, add_special_tokens=False)
        build = build_dream
    else:
        tokenizer = Tokenizer.from_file(str(weights / "tokenizer.json"))
        encode = lambda word: tokenizer.encode(word, add_special_tokens=False).ids
        build = build_illada
    options = [encode("no"), encode("yes")]
    if any(len(option) != 1 for option in options):
        raise ValueError("Both candidates must be single tokens.")
    candidates = [option[0] for option in options]
    sets = [kind, "choice"] if kind == "dream" else [kind]
    # 沿用冻结清单的题号和分组，避免换模型后根据答题表现重新划分。选择梯度的后续测试单独存放。
    specs = {
        name: json.loads((manifests / f"{name}.json").read_text()) for name in sets
    }
    wanted = {
        qid for spec in specs.values() for ids in spec["ids"].values() for qid in ids
    }
    records = {}
    for filename in ("dev.parquet", "train-00000.parquet", "train-00001.parquet"):
        for raw in source_records(assets / "hotpot" / filename):
            if raw["id"] in wanted:
                record = build(raw, tokenizer, candidates)
                if record is None or raw["id"] in records:
                    raise ValueError(f"Ineligible or duplicate record {raw['id']}")
                records[raw["id"]] = record
    if records.keys() != wanted:
        raise ValueError("Frozen IDs are missing from the dataset.")
    run.mkdir(parents=True, exist_ok=True)
    for name, spec in specs.items():
        split = {s: [records[qid] for qid in ids] for s, ids in spec["ids"].items()}
        data = split["test"] if name == "choice" else split
        filename = "choice-data.json" if name == "choice" else "data.json"
        encoded = (json.dumps(data, indent=2) + "\n").encode()
        # 连同题目顺序、分词和掩码区间一起校验。题号相同但输入不同也会改变实验结果。
        if hashlib.sha256(encoded).hexdigest() != spec["data_sha256"]:
            raise ValueError(
                f"{name} tokenization differs from the archived experiment."
            )
        (run / filename).write_bytes(encoded)
        print(name, {s: len(rows) for s, rows in split.items()}, spec["data_sha256"])
