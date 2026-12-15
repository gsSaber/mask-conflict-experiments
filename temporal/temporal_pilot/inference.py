"""FP32 Dream forward-only evaluation on date-conditioned two-option questions."""

import argparse
from datetime import date
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import tempfile
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cloud"))
from mac_prefix_stream import model_for_stage
from dream_validation import view as historical_view

WEIGHTS = ROOT / "weights/dream7b"
ADAPTERS = ROOT / "results/remote-validation/dream7b/training-v2"
HERE = ROOT / "results/temporal-pilot"
STATES = ("base", "11", "22", "33")
PROTOCOL = ROOT / "reports/temporal-pilot/PILOT_PROTOCOL.md"
MASK = 151666


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=path.name + ".", delete=False
    ) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_signature(state):
    raw = read(WEIGHTS / "verified.json")
    spec = {
        "state": state,
        "revision": raw["revision"],
        "weight_manifest_sha256": file_hash(WEIGHTS / "verified.json"),
    }
    if state != "base":
        path = ADAPTERS / f"random-{state}/latest.pt"
        spec["adapter_sha256"] = file_hash(path)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["step"] != 400 or int(saved["seed"]) != int(state):
            raise ValueError(f"Unexpected recorded adapter for seed {state}")
    return spec


def token_hash(ids):
    return digest(json.dumps(ids, separators=(",", ":")).encode())


def filtered_doc(pair, target):
    cutoff = date.fromisoformat(pair["dates"][target])
    candidates = [
        (date.fromisoformat(d["as_of"][:10]), d["source_url"], i)
        for i, d in enumerate(pair["docs"])
    ]
    eligible = [c for c in candidates if c[0] <= cutoff]
    if not eligible:
        return ()
    # Stable URL tie-break, independent of the correct old/new answer.
    return (sorted(eligible, key=lambda c: (-c[0].toordinal(), c[1]))[0][2],)


def make_inputs(pairs, tokenizer, retrieval=None):
    if retrieval is not None:
        if set(retrieval) != {str(p["id"]) for p in pairs}:
            raise ValueError("Retrieval map must cover exactly the frozen pair IDs")
    letters = [
        tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")
    ]
    if any(len(x) != 1 for x in letters):
        raise ValueError("Expected one-token uppercase A and B")
    candidate_ids = [x[0] for x in letters]
    rows, unique = [], {}
    seen = set()
    for pair in pairs:
        if pair["id"] in seen:
            raise ValueError("Duplicate pair id")
        seen.add(pair["id"])
        assert len(pair["dates"]) == len(pair["answers"]) == len(pair["docs"]) == 2
        assert date.fromisoformat(pair["dates"][0]) < date.fromisoformat(
            pair["dates"][1]
        )
        assert len({s.strip().casefold() for s in pair["answers"]}) == 2
        for target in (0, 1):
            conditions = {
                "single": [(target,)],
                "both": [(0, 1), (1, 0)],
                "filtered": [filtered_doc(pair, target)],
                "none": [()],
            }
            if retrieval is not None:
                retrieved = retrieval[str(pair["id"])][target]
                indices = ()
                if retrieved is not None:
                    cutoff = date.fromisoformat(pair["dates"][target])
                    if date.fromisoformat(retrieved["as_of"][:10]) > cutoff:
                        raise ValueError("Corpus filter returned a future document")
                    indices = (
                        next(
                            (
                                i
                                for i, item in enumerate(pair["docs"])
                                if item["source_url"] == retrieved["source_url"]
                            ),
                            -1,
                        ),
                    )
                conditions["corpus_filtered"] = [indices]
            for condition, orders in conditions.items():
                for docs in orders:
                    if condition == "corpus_filtered":
                        displayed = [] if retrieved is None else [retrieved]
                    else:
                        displayed = [pair["docs"][i] for i in docs]
                    excerpts = [
                        f"{d['title']} (document date {d['as_of'][:10]})\n{d['text']}"
                        for d in displayed
                    ]
                    evidence = (
                        "\n\n".join(excerpts) if excerpts else "(No document supplied.)"
                    )
                    for options in ((0, 1), (1, 0)):
                        prompt = (
                            "Answer the question as of the specified date. Use any supplied documents and "
                            "their dates. Choose one option and respond with the single letter A or B.\n\n"
                            f"Requested date: {pair['dates'][target]}\n\nDocuments:\n{evidence}\n\n"
                            f"Question: {pair['question']}\nA. {pair['answers'][options[0]]}\n"
                            f"B. {pair['answers'][options[1]]}\nAnswer with A or B."
                        )
                        chat = tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        prefix = tokenizer.encode(chat, add_special_tokens=False)
                        for letter, candidate in zip(
                            ("A", "B"), candidate_ids, strict=True
                        ):
                            if tokenizer.encode(
                                chat + letter, add_special_tokens=False
                            ) != prefix + [candidate]:
                                raise ValueError(
                                    "Answer token changes at the chat boundary"
                                )
                        if MASK in prefix:
                            raise ValueError("Unexpected mask in source text")
                        ids = prefix + [MASK]
                        signature = token_hash(ids)
                        unique.setdefault(signature, ids)
                        rows.append(
                            {
                                "pair_id": pair["id"],
                                "cluster": pair["cluster"],
                                "target_date_index": target,
                                "condition": condition,
                                "doc_order": list(docs),
                                "retrieved_url": displayed[0]["source_url"]
                                if condition in {"filtered", "corpus_filtered"}
                                and displayed
                                else None,
                                "option_order": list(options),
                                "input_sha256": signature,
                                "length": len(ids),
                            }
                        )
    return rows, unique, candidate_ids


def load_sentinel(unique):
    # Previously measured MPS examples from the completed HotpotQA study, not pilot items.
    historical = read(ROOT / "results/semantic-followup/data.json")
    old_cases = []
    for index in (0, 1, 128, 129):
        row = historical[index]
        ids = historical_view(row, 0, "A")
        signature = token_hash(ids)
        unique[signature] = ids
        old_cases.append((signature, index, row["candidates"], row["label"]))
    return old_cases


def chunks(unique, limit=6, max_padded_tokens=1800):
    batches = []
    keys = sorted(unique, key=lambda k: (len(unique[k]), k))
    at = 0
    while at < len(keys):
        size = min(limit, len(keys) - at)
        while size > 1 and size * len(unique[keys[at + size - 1]]) > max_padded_tokens:
            size -= 1
        batches.append(keys[at : at + size])
        at += size
    return batches


def head(model, index):
    needed = {"model.norm.weight", "lm_head.weight"}
    for shard in {index[k] for k in needed}:
        with safe_open(WEIGHTS / shard, framework="pt", device="cpu") as f:
            for name in needed:
                if index[name] == shard:
                    module, field = name.rsplit(".", 1)
                    tensor = f.get_tensor(name).to(device="mps", dtype=torch.float32)
                    setattr(
                        model.get_submodule(module),
                        field,
                        torch.nn.Parameter(tensor, requires_grad=False),
                    )


@torch.inference_mode()
def forward(state, unique, candidates, sentinels, batch_size, scratch):
    metadata = read(WEIGHTS / "verified.json")
    index = read(WEIGHTS / "model.safetensors.index.json")["weight_map"]
    num_layers = int(read(WEIGHTS / "config.json")["num_hidden_layers"])
    batches = chunks(unique, limit=batch_size)
    width = int(read(WEIGHTS / "config.json")["hidden_size"])
    projected_bytes = sum(
        len(batch) * max(len(unique[k]) for k in batch) * width * 4 for batch in batches
    )
    spill = projected_bytes > 8 * 2**30
    stored, scores, sentinel_checks = {}, {}, {}
    watch = {k: (i, ids, y) for k, i, ids, y in sentinels}
    max_driver = 0
    timings = []
    for begin in range(0, num_layers, 4):
        stop = min(begin + 4, num_layers)
        start = time.monotonic()
        model = model_for_stage(begin, stop, state, metadata, index)
        if stop == num_layers:
            head(model, index)
        for j, batch in enumerate(batches):
            lengths = torch.tensor([len(unique[k]) for k in batch], device="mps")
            width = max(len(unique[k]) for k in batch)
            positions = torch.arange(width, device="mps")[None, :]
            valid = positions < lengths[:, None]
            if begin == 0:
                x = torch.tensor(
                    [unique[k] + [151643] * (width - len(unique[k])) for k in batch],
                    device="mps",
                )
                hidden = model.model.embed_tokens(x)
            else:
                if spill:
                    hidden = load_file(scratch / f"{j}.safetensors")["hidden"].to("mps")
                else:
                    hidden = stored.pop(j).to("mps")
            rotary = model.model.rotary_emb(hidden, positions)
            for layer in model.model.layers[begin:stop]:
                hidden = layer(
                    hidden,
                    attention_mask=valid[:, None, None, :],
                    position_ids=positions,
                    position_embeddings=rotary,
                    use_cache=False,
                )[0]
            if stop < num_layers:
                host = hidden.cpu().contiguous()
                if spill:
                    save_file({"hidden": host}, scratch / f"{j}.safetensors")
                else:
                    stored[j] = host
                del host
            else:
                # Dream shifts logits one place right in its native generation code.
                selected = hidden[torch.arange(len(batch), device="mps"), lengths - 2]
                logits = model.lm_head(model.model.norm(selected)).float()
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Non-finite Dream logits")
                log_z = logits.logsumexp(-1).cpu().tolist()
                top = logits.argmax(-1).cpu().tolist()
                letters = logits[:, candidates].cpu().tolist()
                for i, k in enumerate(batch):
                    scores[k] = {
                        "logits": letters[i],
                        "log_z_full": log_z[i],
                        "top1_id": top[i],
                    }
                    if k in watch:
                        idx, ids, label = watch[k]
                        s = logits[i, ids].cpu().double()
                        sentinel_checks[idx] = {
                            "ce": float(log_z[i] - s[label]),
                            "candidate_ce": float(s.logsumexp(0) - s[label]),
                        }
            max_driver = max(max_driver, torch.mps.driver_allocated_memory())
            del hidden
            if j % 12 == 0:
                torch.mps.synchronize()
                torch.mps.empty_cache()
        del model, layer, rotary
        gc.collect()
        torch.mps.synchronize()
        torch.mps.empty_cache()
        timings.append(time.monotonic() - start)
        print(
            state,
            "layers",
            stop,
            "of",
            num_layers,
            "batch count",
            len(batches),
            "elapsed",
            round(timings[-1], 1),
            flush=True,
        )
    baseline = read(ROOT / f"results/semantic-followup/{state}/baseline.json")["0"][
        "A"
    ]["rows"]
    err = {
        key: max(
            abs(values[key] - baseline[key][idx])
            for idx, values in sentinel_checks.items()
        )
        for key in ("ce", "candidate_ce")
    }
    if max(err.values()) > 0.001:
        raise ValueError(f"{state} fails archived precision check: {err}")
    return scores, {
        "layer_group_seconds": timings,
        "max_sampled_mps_driver_bytes": max_driver,
        "activation_cache": "temporary disk" if spill else "CPU memory",
        "projected_activation_cache_bytes": projected_bytes,
        "sentinel_count": len(sentinel_checks),
        "sentinel_max_abs_error": err,
    }


def summarize_row(row, score, token_ids):
    a, b = score["logits"]
    lse = max(a, b) + math.log1p(math.exp(-abs(a - b)))
    p_a = math.exp(a - lse)
    gold = row["option_order"].index(row["target_date_index"])
    return {
        **row,
        **score,
        "p_A": p_a,
        "p_correct": p_a if gold == 0 else 1 - p_a,
        "gold_letter": ("A", "B")[gold],
        "retrieval_abstained": row["condition"] in {"filtered", "corpus_filtered"}
        and not row["doc_order"],
        "argmax_correct": bool(
            (p_a if gold == 0 else 1 - p_a) > 0.500001
            and (
                row["condition"] not in {"filtered", "corpus_filtered"}
                or row["doc_order"]
            )
        ),
        "option_mass": math.exp(lse - score["log_z_full"]),
        "top1_is_option": score["top1_id"] in token_ids,
    }


def evaluate(args):
    torch.set_num_threads(4)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    tokenizer = AutoTokenizer.from_pretrained(
        WEIGHTS, trust_remote_code=True, local_files_only=True
    )
    # Repeat immutable base weight checks once per invocation, independently of per-row parity.
    for name, spec in read(WEIGHTS / "verified.json")["files"].items():
        path = WEIGHTS / name
        if path.stat().st_size != spec["size"] or file_hash(path) != spec["sha256"]:
            raise ValueError(f"Unexpected base shard: {name}")
    rows, unique, candidate_ids = make_inputs(
        read(args.data), tokenizer, read(args.retrieval)
    )
    if not rows:
        raise ValueError("Pilot input is empty")
    sentinel = load_sentinel(unique)
    specs = {
        "data_sha256": file_hash(args.data),
        "retrieval_sha256": file_hash(args.retrieval),
        "code_sha256": file_hash(Path(__file__)),
        "protocol_sha256": file_hash(PROTOCOL),
        "streamed_loader_sha256": file_hash(ROOT / "cloud/mac_prefix_stream.py"),
        "dtype": "float32",
        "backend": "mps",
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "verbalizer_ids": candidate_ids,
        "scored_observations": len(rows),
        "unique_forward_inputs_including_sentinels": len(unique),
        "batch_size": args.batch_size,
        "target_alignment": "last mask logit at sequence length minus two",
        "batch_token_limit": 1800,
        "sequence_length_min": min(r["length"] for r in rows),
        "sequence_length_max": max(r["length"] for r in rows),
    }
    for state in args.states:
        start = time.monotonic()
        path = args.out / f"{state}.json"
        sig = {**specs, **model_signature(state)}
        if path.exists():
            if read(path)["signature"] != sig:
                raise FileExistsError(f"{path} has a different signature")
            print("existing", state, flush=True)
            continue
        with tempfile.TemporaryDirectory(prefix="temporal-dream-") as scratch:
            scores, diag = forward(
                state, unique, candidate_ids, sentinel, args.batch_size, Path(scratch)
            )
        results = [
            summarize_row(row, scores[row["input_sha256"]], candidate_ids)
            for row in rows
        ]
        save(
            path,
            {
                "signature": sig,
                "diagnostics": diag,
                "seconds": time.monotonic() - start,
                "rows": results,
            },
        )
        print(
            "completed",
            state,
            "seconds",
            round(time.monotonic() - start, 1),
            "parity",
            diag["sentinel_max_abs_error"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data/pairs.json")
    p.add_argument("--retrieval", type=Path, default=HERE / "data/retrieval.json")
    p.add_argument("--out", type=Path, default=HERE / "scores")
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--states", nargs="+", choices=STATES, default=STATES)
    evaluate(p.parse_args())
