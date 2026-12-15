"""Fetch or verify the immutable inputs for the public-checkpoint experiments."""

import argparse
import hashlib
import subprocess
from pathlib import Path

ASSETS = (
    (
        "mdlm/model.safetensors",
        "https://huggingface.co/kuleshov-group/mdlm-owt/resolve/d0958fa851335ece6c15260ce0025f030673c0fb/model.safetensors",
        "47149e73f7552f39ea9776dbe74d925d25237bcf2ed2e2ec03cdff9d51c82aa4",
    ),
    (
        "mdlm/tokenizer.json",
        "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json",
        "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    ),
    (
        "diffugpt/model.safetensors",
        "https://huggingface.co/diffusionfamily/diffugpt-s/resolve/391d9850148c0beda355a8874bea958a40164c74/model.safetensors",
        "0ae4df25a6e10f43e32e3bfaa292de851d59d0550f1cd609fa3d4c02f07c0534",
    ),
    (
        "diffugpt/tokenizer.json",
        "https://huggingface.co/diffusionfamily/diffugpt-s/resolve/391d9850148c0beda355a8874bea958a40164c74/tokenizer.json",
        "a6aa29bf8416d74ad795a73262b1aa3f985564ee338adbee7ffbc5861f78b6b8",
    ),
    (
        "lambada.jsonl",
        "https://huggingface.co/datasets/EleutherAI/lambada_openai/resolve/900124bf3b8235c6daf21033af9948b3f07346c4/data/lambada_test.jsonl",
        "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226",
    ),
    (
        "qwen/model.safetensors",
        "https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1/resolve/c8d24a3f4adaeef46881b450e1bf7d1005203bd7/model.safetensors",
        "3485d18016ce6c302e8973809b47aa6369d6612ef9978d0690b4575d1193e932",
    ),
    (
        "qwen/tokenizer.json",
        "https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1/resolve/c8d24a3f4adaeef46881b450e1bf7d1005203bd7/tokenizer.json",
        "6d55810de1daf81d1d1259355b4b85810385022ab745be68029295935a4eacf0",
    ),
    (
        "hotpot/dev.parquet",
        "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet",
        "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    ),
    (
        "hotpot/train-00000.parquet",
        "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/train-00000-of-00002.parquet",
        "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
    ),
    (
        "hotpot/train-00001.parquet",
        "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/train-00001-of-00002.parquet",
        "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f",
    ),
)


def checksum(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(out, check_only=False, group=None):
    for rel, url, expected in ASSETS:
        if group is not None and rel.split("/")[0] != group:
            continue
        dest = out / rel
        if not dest.is_file():
            if check_only:
                raise FileNotFoundError(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".download")
            subprocess.run(
                ["curl", "-fLsS", "--retry", "3", url, "-o", str(tmp)], check=True
            )
            if checksum(tmp) != expected:
                raise ValueError(f"Wrong checksum: {tmp}")
            tmp.replace(dest)
        if checksum(dest) != expected:
            raise ValueError(f"Wrong checksum: {dest}")
        print(f"Verified {dest}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/pretrained-assets"))
    p.add_argument("--check-only", action="store_true")
    p.add_argument(
        "--group", choices=["mdlm", "diffugpt", "qwen", "hotpot", "lambada.jsonl"]
    )
    a = p.parse_args()
    fetch(a.out, a.check_only, a.group)
