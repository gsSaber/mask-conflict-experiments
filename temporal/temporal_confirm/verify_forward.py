"""Verify Dream's archived two-option scores on both frozen temporal panels.

Use the Dream environment. All input hashes are verified even in the default
six-row smoke test. The full forward loads one FP32 state at a time on MPS.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .common import OUT, ROOT, STATES, read, sha

CORE = ROOT.parent / "core"
PANELS = ("situated", "templama")
BATCH_SIZE = 6
TOLERANCE = 5e-4


def require(condition, message):
    if not condition:
        raise ValueError(message)


# 按保存的排序恢复当时的文档和选项。本脚本针对早期测试集，不包含日期干预实验新增的 80 组。
def render(pair, row, tokenizer):
    records = []
    for index in row["doc_order"]:
        doc = pair["docs"][index]
        records.append(f"{doc['title']} (document date {doc['as_of'][:10]})\n{doc['text']}")
    evidence = "\n\n".join(records)
    date = pair["dates"][row["target_date_index"]]
    first, second = (pair["answers"][i] for i in row["option_order"])
    prompt = (
        "Answer the question as of the specified date. Use any supplied documents and "
        "their dates. Choose one option and respond with the single letter A or B.\n\n"
        f"Requested date: {date}\n\nDocuments:\n{evidence}\n\n"
        f"Question: {pair['question']}\nA. {first}\nB. {second}\nAnswer with A or B."
    )
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    return tokenizer.encode(text, add_special_tokens=False) + [151666]


def verified_rows(panel, state, tokenizer, spec, adapter_hash):
    directory = OUT / panel
    frozen = read(directory / "freeze.json")
    archive = read(directory / "scores" / f"{state}.json")
    sig = archive["signature"]
    require(sig["panel"] == panel and sig["weights"]["state"] == state, "Wrong archive")
    require(sig["weights"]["revision"] == spec["revision"], "Wrong base revision")
    require(sig["weights"].get("adapter_sha256") == adapter_hash, "Wrong adapter endpoint")
    require(
        sig["pairs_sha256"] == frozen["pairs_sha256"] == sha(directory / "pairs.json"),
        "Frozen panel changed",
    )
    pairs = {str(p["id"]): p for p in read(directory / "pairs.json")}
    require(len(pairs) == frozen["n"] and len(archive["rows"]) == 12 * len(pairs), "Panel size")
    letters = sig["letters"]
    for letter, token in zip("AB", letters, strict=True):
        require(
            tokenizer.encode(letter, add_special_tokens=False) == [token], "Letter encoding"
        )
    examples = []
    for row in archive["rows"]:
        seq = render(pairs[str(row["pair_id"])], row, tokenizer)
        # 核对分词序列后再运行模型，排除提示模板或选项顺序变化造成的差异。
        digest = hashlib.sha256(json.dumps(seq, separators=(",", ":")).encode()).hexdigest()
        require(len(seq) == row["length"] and digest == row["input_sha256"], "Input drift")
        examples.append((seq, row))
    print(f"{state} {panel}: {len(examples)} archived input hashes verified.", flush=True)
    return examples, letters


def compare(model, examples, letters):
    import torch

    # Right-pad and read the position immediately before the answer mask,
    # following the native Dream shift. No generation or option sampling.
    max_delta = 0.0
    for offset in range(0, len(examples), BATCH_SIZE):
        seqs, rows = zip(*examples[offset : offset + BATCH_SIZE])
        width = max(map(len, seqs))
        lengths = torch.tensor(list(map(len, seqs)), device="mps")
        tokens = torch.tensor([s + [151643] * (width - len(s)) for s in seqs], device="mps")
        valid = torch.arange(width, device="mps")[None, :] < lengths[:, None]
        hidden = model.model(
            tokens, attention_mask=valid[:, None, None, :], use_cache=False
        ).last_hidden_state
        # Dream 的预测位置在答案掩码之前，批次里的每行都要用自己的有效长度定位。
        selected = hidden[torch.arange(len(rows), device="mps"), lengths - 2]
        logits = model.lm_head(selected).float()
        require(torch.isfinite(logits).all().item(), "Non-finite logits")
        require(logits.argmax(-1).tolist() == [r["top1_id"] for r in rows], "Top token differs")
        got = torch.cat((logits[:, letters], logits.logsumexp(-1, keepdim=True)), dim=1).cpu()
        ref = torch.tensor([r["logits"] + [r["log_z_full"]] for r in rows])
        delta = (got - ref).abs().max().item()
        require(delta <= TOLERANCE, f"Score drift {delta} exceeds {TOLERANCE}")
        max_delta = max(delta, max_delta)
    return max_delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", choices=STATES)
    parser.add_argument("--weights", type=Path, default=CORE / "weights/dream")
    parser.add_argument("--adapters", type=Path, default=ROOT.parent / "adapters")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="Run all 924 forwards for this state")
    mode.add_argument(
        "--inputs-only", action="store_true", help="Check tokenization without model inference"
    )
    args = parser.parse_args()

    import torch
    from transformers import AutoConfig, AutoTokenizer

    sys.path.insert(0, str(CORE))
    from large_models.apple import _model_slice
    from mask_conflict.fetch_assets import checksum
    from safetensors.torch import load_file

    torch.set_num_threads(4)
    spec = read(CORE / "data/model_specs/dream.json")
    for file, expected in spec["config_files"].items():
        require(checksum(args.weights / file) == expected, f"Checksum mismatch: {file}")
    local = {"local_files_only": True, "trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained(args.weights, **local)
    adapter = adapter_hash = None
    if args.state != "base":
        name = f"dream-{args.state}.safetensors"
        meta = read(args.adapters / "manifest.json")[name]
        adapter_hash = meta["original_checkpoint_sha256"]
        if not args.inputs_only:
            require(
                checksum(args.adapters / name) == meta["sha256"], f"Checksum mismatch: {name}"
            )
            adapter = load_file(str(args.adapters / name))
    panels = {p: verified_rows(p, args.state, tokenizer, spec, adapter_hash) for p in PANELS}
    if args.inputs_only:
        return

    if not torch.backends.mps.is_available():
        raise RuntimeError("Fresh Dream forwards require Apple MPS. Use --inputs-only for CPU.")
    for file, item in spec["files"].items():
        require(checksum(args.weights / file) == item["sha256"], f"Checksum mismatch: {file}")
    config = AutoConfig.from_pretrained(args.weights, **local)
    config.use_cache = False
    index = read(args.weights / "model.safetensors.index.json")["weight_map"]
    with torch.inference_mode():
        model = _model_slice(
            args.weights, config, index, 0, config.num_hidden_layers, adapter, last=True
        )
        for panel, (examples, letters) in panels.items():
            if args.all:
                examples.sort(key=lambda x: (len(x[0]), x[1]["input_sha256"]))
            else:
                examples = examples[:BATCH_SIZE]
            delta = compare(model, examples, letters)
            print(
                f"{args.state} {panel}: {len(examples)} fresh forwards, all top tokens match, "
                f"max absolute A/B logit or log-partition difference {delta:.8g}.",
                flush=True,
            )


if __name__ == "__main__":
    main()
