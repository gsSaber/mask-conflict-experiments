"""Prompt-format robustness for the Tiny-A2D annotated-evidence test."""

import argparse
import json
import time
from pathlib import Path

import torch

from .annotated_evidence import enc, select_candidates
from .experiment import save_json
from .native_probe import perturb
from .position import init_manifest
from .public_experiment import Cache
from .qwen_mdlm import QwenMDLM, get_qwen_tokens


def wrap(r, tok, mask):
    pre = enc(
        tok,
        "<|im_start|>user\nRead the passages and answer the question with exactly one word.\n",
    )
    suffix = enc(
        tok, "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
    )
    drop = enc(tok, "Answer:")
    old = r["x"]
    assert all(x[-1] == mask and x[-1 - len(drop) : -1] == drop for x in old)
    v = [pre + x[1 : -1 - len(drop)] + suffix + [mask] for x in old]
    assert all(x.count(mask) == r["mask_count"] and not set(x) & set(r["c"]) for x in v)
    return r | {"x": v, "index": len(v[0]) - 1}


def run(args):
    out = Path(args.out)
    init_manifest(out, args)
    start = time.monotonic()
    torch.set_num_threads(4)
    root = Path(args.assets)
    tok, mask = get_qwen_tokens(root)
    m = QwenMDLM(root / "qwen" / "model.safetensors", args.device)
    sections = json.loads((Path(args.evidence) / "qwen-data.json").read_text())
    rows = {p: [wrap(r, tok, mask) for r in xs] for p, xs in sections.items()}
    probe, test = (Cache(m, rows[p], False, batch_size=12) for p in ("probe", "test"))
    for c in (probe, test):
        select_candidates(c)
    result = {
        "candidate": test.evaluate(rows=True),
        "updates": perturb(m, probe, test, (0, 1, 2)),
    }
    save_json(out / "qwen-chat.json", result)
    save_json(out / "completed.json", {"wall_seconds": time.monotonic() - start})
    print(
        [
            (v, result["candidate"][v]["nll"], result["candidate"][v]["acc"])
            for v in "ABC"
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--assets", default="results/pretrained-assets")
    p.add_argument("--evidence", default="results/review-evidence")
    p.add_argument("--device", default="mps")
    run(p.parse_args())
