"""Replay actual new forwards from the public base, exported adapters and integrated artifact."""

import argparse
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file
from .common import ROOT, OUT, read, sha, pairs, order, user_text


def weights_for(args):
    if args.state == "base":
        return None
    name = f"{args.family}-{args.state}.safetensors"
    spec = read(args.adapters / "manifest.json")[name]
    if args.family == "qwen":
        original = read(OUT / "qwen" / f"{args.state}.json")["signature"][
            "adapter_sha256"
        ]
    else:
        original = read(OUT / "generation" / args.state / "signature.json")[
            "weight_spec"
        ]["adapter_sha256"]
    if original != spec["original_checkpoint_sha256"]:
        raise ValueError("Adapter is not from the recorded training endpoint")
    path = args.adapters / name
    if sha(path) != spec["sha256"]:
        raise ValueError(name)
    return load_file(str(path))


def selected_groups(groups, all_groups):
    return groups if all_groups else [groups[0]]


@torch.inference_mode()
def run_qwen(args, adapter):
    from mask_conflict.qwen_mdlm import QwenMDLM
    from tokenizers import Tokenizer
    import torch.nn.functional as F

    class Adapted(QwenMDLM):
        def linear(self, x, name):
            y = super().linear(x, name)
            key = name.replace(".", "_")
            if key + ".a.weight" in self.added:
                y = y + 2 * F.linear(
                    F.linear(x, self.added[key + ".a.weight"]),
                    self.added[key + ".b.weight"],
                )
            return y

    path = args.weights / "model.safetensors"
    score = read(OUT / "qwen" / f"{args.state}.json")
    spec = score["signature"]
    assert sha(path) == spec["base_sha256"]
    from mask_conflict.fetch_assets import ASSETS as asset_manifest

    tokenizer_sha = next(
        h for rel, _, h in asset_manifest if rel == "qwen/tokenizer.json"
    )
    assert sha(args.weights / "tokenizer.json") == tokenizer_sha

    model = Adapted(path, "mps")
    model.added = {k: v.to("mps") for k, v in (adapter or {}).items()}
    tk = Tokenizer.from_file(str(args.weights / "tokenizer.json"))
    mask = tk.token_to_id("<|mask|>")
    enc = lambda text: tk.encode(text, add_special_tokens=False).ids
    letters = [enc(" " + k)[0] for k in ("A", "B")]
    assert letters == spec["letters"]
    lookup = {(p, str(q["id"])): q for p in ("situated", "templama") for q in pairs(p)}
    rows = score["rows"]
    delta = 0.0
    count = 0
    for group in selected_groups(
        [rows[i : i + 12] for i in range(0, len(rows), 12)], args.all
    ):
        seqs = []
        for r in group:
            q = lookup[r["panel"], str(r["pair_id"])]
            prompt = user_text(
                q, r["target_date_index"], r["doc_order"], r["option_order"]
            )
            seqs.append(
                enc(
                    "<|im_start|>user\n"
                    + prompt
                    + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
                )
                + [mask]
            )
        lens = torch.tensor([len(x) for x in seqs], device="mps")
        width = max(map(len, seqs))
        x = torch.tensor(
            [s + [model.pad_id] * (width - len(s)) for s in seqs], device="mps"
        )
        h = model.hidden(x, lens)
        y = model.decode(h[torch.arange(len(x), device="mps"), lens - 1]).cpu()
        ref = torch.tensor([r["logits"] for r in group])
        delta = max(delta, float((y[:, letters] - ref).abs().max()))
        assert y.argmax(1).tolist() == [r["top1_id"] for r in group]
        count += len(group)
    if delta > 0.0005:
        raise ValueError(f"Qwen letter-logit deviation {delta}")
    print(
        f"Qwen: {count} fresh forwards; maximum two-letter logit difference {delta:.8g}"
    )


@torch.inference_mode()
def run_dream(args, adapter):
    import hashlib, json
    from transformers import AutoConfig, AutoTokenizer
    from large_models.apple import _model_slice

    weights = args.weights
    spec = read(args.core / "data/model_specs/dream.json")
    assert all(sha(weights / n) == v["sha256"] for n, v in spec["files"].items())
    assert all(sha(weights / n) == v for n, v in spec["config_files"].items())
    config = AutoConfig.from_pretrained(
        weights, local_files_only=True, trust_remote_code=True
    )
    config.use_cache = False
    model = _model_slice(
        weights,
        config,
        read(weights / "model.safetensors.index.json")["weight_map"],
        0,
        config.num_hidden_layers,
        adapter,
        last=True,
    )
    tk = AutoTokenizer.from_pretrained(
        weights, local_files_only=True, trust_remote_code=True
    )
    pmap = {(p, str(q["id"])): q for p in ("situated", "templama") for q in pairs(p)}
    dr = OUT / "generation" / args.state
    sig = read(dr / "signature.json")
    count = 0
    mismatches = 0
    for f in selected_groups(sorted((dr / "batches").glob("*.json")), args.all):
        group = read(f)
        seqs = []
        for r in group:
            q = pmap[r["panel"], str(r["pair_id"])]
            ds = (
                (r["target"],)
                if r["condition"] == "single"
                else order(r["panel"], str(q["id"]))
            )
            prompt = user_text(q, r["target"], ds)
            s = tk.encode(
                tk.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                ),
                add_special_tokens=False,
            )
            assert (
                hashlib.sha256(
                    json.dumps(s, separators=(",", ":")).encode()
                ).hexdigest()
                == r["input_sha256"]
            )
            seqs.append(s)
        width = max(map(len, seqs))
        pad = tk.pad_token_id
        x = torch.tensor([[pad] * (width - len(s)) + s for s in seqs], device="mps")
        att = torch.tensor(
            [[0] * (width - len(s)) + [1] * len(s) for s in seqs], device="mps"
        )
        out = model.diffusion_generate(
            x,
            attention_mask=att,
            max_new_tokens=sig["slots"],
            steps=sig["steps"],
            alg=sig["algorithm"],
            temperature=0.0,
            alg_temp=0.0,
            top_p=None,
            top_k=None,
            mask_token_id=model.config.mask_token_id,
            return_dict_in_generate=False,
        )
        actual = out[:, width:].cpu().tolist()
        mismatches += sum(
            v != r["token_ids"] for v, r in zip(actual, group, strict=True)
        )
        count += len(group)
    print(
        f"Dream: {count} fresh generations; {mismatches} suffixes differ at the token level"
    )
    if mismatches:
        raise ValueError(
            "Token-level replay differs; check runtime versions and recorded text."
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("qwen", "dream"))
    p.add_argument("state", choices=("base", "11", "22", "33"))
    p.add_argument("--core", type=Path, default=ROOT.parent / "core")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--adapters", type=Path, required=True)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    a.core = a.core.resolve()
    sys.path.insert(0, str(a.core))
    torch.set_num_threads(4)
    if a.family == "dream" and a.state not in ("base", "11"):
        p.error("Direct generation uses base and 11.")
    (run_qwen if a.family == "qwen" else run_dream)(a, weights_for(a))
