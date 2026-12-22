"""Equal-count evidence removal on non-copy, annotated natural QA."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .experiment import save_json
from .native_probe import perturb
from .position import init_manifest
from .public_data import get_tokenizer
from .public_experiment import Cache
from .public_model import Denoiser, digest
from .qwen_mdlm import QwenMDLM, get_qwen_tokens

NO_COPY = re.compile(r"\b(?:yes|no)\b", re.IGNORECASE)


def enc(tk, text):
    return tk.encode(text, add_special_tokens=False).ids


# HotpotQA 的小模型对照。仅取两个支持句来自不同页面的判断题，排除问题或材料中直接出现 yes/no 的情况。
def annotation(path):
    rows = pq.read_table(path).to_pylist()
    rows = sorted(rows, key=lambda x: hashlib.sha256(x["id"].encode()).hexdigest())
    for r in rows:
        a = r["answer"].lower().strip()
        if a not in {"yes", "no"} or NO_COPY.search(r["question"]):
            continue
        facts = r["supporting_facts"]
        supp = list(zip(facts["title"], facts["sent_id"], strict=True))
        if len(supp) != 2 or supp[0][0] == supp[1][0]:
            continue
        context = dict(
            zip(r["context"]["title"], r["context"]["sentences"], strict=True)
        )
        try:
            evidence = [context[t][i].strip() for t, i in supp]
        except (KeyError, IndexError):
            continue
        if any(NO_COPY.search(s) for s in evidence):
            continue
        h = int(hashlib.sha256(r["id"].encode()).hexdigest()[:16], 16)
        rng = np.random.default_rng(h)
        if h % 2:
            evidence.reverse()
        distractors = []
        for t in sorted(context):
            if t in facts["title"]:
                continue
            choices = [
                s.strip()
                for s in context[t]
                if 120 <= len(s) <= 320 and not NO_COPY.search(s)
            ]
            if choices:
                distractors.append(choices[0])
        if len(distractors) < 2:
            continue
        indices = rng.permutation(len(distractors))[:2]
        order = rng.permutation(4).tolist()
        chunks = evidence + [distractors[i] for i in indices]
        yield {
            "id": r["id"],
            "question": r["question"],
            "answer": a,
            "titles": sorted(t for t, _ in supp),
            "sentences": chunks,
            "order": order,
        }


def token_row(r, tk, mask, start):
    prefix = enc(tk, "Passages:")
    bos = [start]
    separate = enc(tk, "\n")
    arr = [enc(tk, " " + s) for s in r["sentences"]]
    # 以第一条支持句的词元数为准，两个干扰片段都截成这个长度，避免遮挡量随证据条件变化。
    count = len(arr[0])
    if (
        not 8 <= count <= 40
        or len(arr[1]) > 72
        or any(len(arr[j]) < count for j in (2, 3))
    ):
        return None
    # Keep equal-length distractor windows but retain all of each selected supporting sentence.
    # Explicitly separate separately tokenized phrases with newlines.
    arr[2] = arr[2][:count]
    arr[3] = arr[3][:count]
    xs, pos = bos + prefix, []
    for j in r["order"]:
        xs = xs + separate
        pos.append((j, len(xs)))
        xs = xs + arr[j]
    ending = enc(tk, "\nQuestion: " + r["question"] + "\nAnswer:")
    candidate = [enc(tk, " " + a) for a in ("no", "yes")]
    y = int(r["answer"] == "yes")
    x = xs + ending
    if mask in x or len(x) > 190 or any(len(c) != 1 for c in candidate):
        return None
    candidate = [c[0] for c in candidate]
    # The constructed input must not contain either candidate token.
    if any(c in x for c in candidate):
        return None
    j = len(x)
    x = x + [mask]
    ix = dict(pos)
    views = []
    # A、C 各遮一个干扰片段，B 遮第一条支持句。三者都隐藏答案，且共享其余文本和排列。
    for v in (2, 0, 3):
        out = x.copy()
        out[ix[v] : ix[v] + count] = [mask] * count
        views.append(out)
    return {
        "x": views,
        "index": j,
        "y": candidate[y],
        "c": candidate,
        "y_class": y,
        "id": r["id"],
        "titles": r["titles"],
        "mask_count": count + 1,
    }


def build(path, tokens):
    ok = []
    for row in annotation(path):
        vectors = {k: token_row(row, *token) for k, token in tokens.items()}
        # 只保留所有分词器都能构造的题，减少模型间因样本不同产生的差异。
        if all(v is not None for v in vectors.values()):
            ok.append(vectors)
    out = {"probe": [], "test": []}
    # 跨探测和测试集合登记已选的支持页面，阻止同页内容重复使用。随后按较少的答案类别截齐样本数。
    used_titles = set()
    per_class = min(
        sum(next(iter(r.values()))["y_class"] == c for r in ok) for c in (0, 1)
    )
    probe_cap = max(24, min(48, per_class // 3))
    for part, cap in [("probe", probe_cap), ("test", 96)]:
        counts = [0, 0]
        for row in ok:
            sample = next(iter(row.values()))
            cl = sample["y_class"]
            if counts[cl] >= cap or not set(sample["titles"]).isdisjoint(used_titles):
                continue
            counts[cl] += 1
            used_titles.update(sample["titles"])
            out[part].append(row)
        n = min(counts)
        if n < 24:
            raise ValueError(f"Insufficient balanced {part} sample: {counts}")
        out[part] = [
            r
            for cl in (0, 1)
            for r in [r for r in out[part] if next(iter(r.values()))["y_class"] == cl][
                :n
            ]
        ]
    return out, len(ok)


def select_candidates(cache):
    cache.vocab = torch.tensor([r["c"] for r in cache.rows], device=cache.device)
    cache.y = torch.tensor([r["y_class"] for r in cache.rows], device=cache.device)


@torch.no_grad()
def check_cache(net, cache):
    errors = []
    for i in range(min(4, cache.n)):
        length, j = int(cache.lens[i]), int(cache.index[i])
        x = cache.input_ids[0, i : i + 1, :length]
        w = net.decode(net.hidden(x)[:, j])
        logits = cache.forward(0, slice(i, i + 1), None, full=True)
        err = float((w - logits).abs().max())
        if err > 0.01:
            raise ValueError(f"padded/unpadded mismatch: {err}")
        errors.append(err)
    return max(errors)


def run(args):
    out, assets, root = Path(args.out), Path(args.assets), Path(args.results)
    torch.set_num_threads(4)
    init_manifest(out, args)
    start = time.monotonic()
    gpt = {k: (*get_tokenizer(assets, k), 50256) for k in ("mdlm", "diffugpt")}
    tk, mask = get_qwen_tokens(assets)
    all_tokens = gpt | {"qwen": (tk, mask, 151643)}
    grid, n = build(assets / "hotpot" / "dev.parquet", all_tokens)
    save_json(
        out / "split.json",
        {
            "eligible": n,
            "data_sha256": digest(assets / "hotpot" / "dev.parquet"),
            "ids": {
                part: [r["mdlm"]["id"] for r in rows] for part, rows in grid.items()
            },
            "sizes": {p: len(r) for p, r in grid.items()},
        },
    )
    for k in args.kinds:
        trained = assets / k / "model.safetensors"
        net = (
            QwenMDLM(trained, args.device)
            if k == "qwen"
            else Denoiser(k, trained, args.device)
        )
        save_json(
            out / f"{k}-data.json", {p: [r[k] for r in rr] for p, rr in grid.items()}
        )
        caches = {
            p: Cache(
                net, [r[k] for r in rr], False, batch_size=12 if k == "qwen" else 24
            )
            for p, rr in grid.items()
        }
        test, probe = caches["test"], caches["probe"]
        a = {
            "full_vocab": test.evaluate(rows=True),
            "cache_error": check_cache(net, test),
            "parameters": net.count,
            "weights_sha256": digest(trained),
        }
        # 先记录完整词表结果，再限制为 no 和 yes。这里的单步实验优化二选一损失，不能直接与全词表损失比较大小。
        for ds in (probe, test):
            select_candidates(ds)
        a["candidate"] = test.evaluate(rows=True)
        a["updates"] = perturb(net, probe, test, (0, 1, 2))
        save_json(out / f"{k}-hotpot.json", a)
        print(
            k,
            "HotpotQA",
            [
                (
                    v,
                    round(a["candidate"][v]["nll"], 4),
                    round(a["candidate"][v]["acc"], 4),
                )
                for v in "ABC"
            ],
            flush=True,
        )
        if k == "qwen":
            # Use the same LAMBADA passage IDs as earlier where the Qwen tokenization
            # satisfies the same copy filter; no ranking by model outputs.
            formal = json.loads(
                (root / "round3-mdlm" / "natural-data.json").read_text()
            )
            raw_path = assets / "lambada.jsonl"
            raw_lines = raw_path.read_text().splitlines()
            rows = {}
            for part, rr in formal.items():
                if part not in {"probe", "test"}:
                    continue
                rows[part] = [
                    rec
                    for old in rr
                    if (
                        rec := qwen_copy(
                            raw_lines[old["line"] - 1], old["id"], tk, mask, old["line"]
                        )
                    )
                    is not None
                ]
            cp, ct = [
                Cache(net, rows[p], False, batch_size=12) for p in ("probe", "test")
            ]
            copy = {
                "zero": ct.evaluate(rows=True),
                "updates": perturb(net, cp, ct, (0, 1, 2)),
                "sizes": {p: len(r) for p, r in rows.items()},
            }
            save_json(out / "qwen-copy-data.json", rows)
            save_json(out / "qwen-copy.json", copy)
            print(
                k,
                "copy",
                [
                    (
                        v,
                        round(copy["zero"][v]["nll"], 4),
                        round(copy["zero"][v]["acc"], 4),
                    )
                    for v in "ABC"
                ],
                flush=True,
            )
    save_json(out / "completed.json", {"wall_seconds": time.monotonic() - start})


# 复制填空的补充检查。按 Qwen 分词重新筛掉不符合条件的短文，子集与原样本不同，不能直接据此排名。
def qwen_copy(line, rid, tk, mask, lineno):
    text = json.loads(line)["text"].strip()
    m = re.search(r" ([A-Za-z]+)$", text)
    tokens = enc(tk, text)
    target = enc(tk, m[0]) if m else []
    if (
        len(target) != 1
        or len(tokens) < 15
        or tokens[-1] != target[0]
        or mask in tokens
    ):
        return None
    x = [151643] + tokens[-127:]
    j, y = len(x) - 1, x[-1]
    matches = [k for k, z in enumerate(x[:-1]) if z == y]
    if len(matches) != 1:
        return None
    e = matches[0]
    nn = sorted(
        (
            i
            for i, t in enumerate(x[:j])
            if i != e
            and abs(i - e) <= 6
            and re.fullmatch(r" [A-Za-z]+", tk.decode([t]))
        ),
        key=lambda i: (abs(i - e), i),
    )
    if len(nn) < 2:
        return None
    if abs(e - nn[0]) == abs(e - nn[1]) and int(rid, 16) % 2:
        nn[0], nn[1] = nn[1], nn[0]
    xs = []
    for i in (nn[0], e, nn[1]):
        v = x.copy()
        v[i] = v[j] = mask
        xs.append(v)
    return {
        "x": xs,
        "index": j,
        "y": y,
        "id": rid,
        "line": lineno,
        "masked_context": [nn[0], e, nn[1]],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--assets", default="results/pretrained-assets")
    p.add_argument("--results", default="results")
    p.add_argument(
        "--kinds",
        nargs="+",
        choices=["mdlm", "diffugpt", "qwen"],
        default=["mdlm", "diffugpt", "qwen"],
    )
    p.add_argument("--device", default="mps")
    run(p.parse_args())
