"""Run the exact toy experiment with matched initialization across position encodings."""

import argparse
import copy
import hashlib
import platform
import shutil
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import LENGTH, Population
from .experiment import save_json, source_hash, train
from .followup import diagnose
from .model import Block, TinyDenoiser


class RotaryBlock(Block):
    def __init__(self, width, heads, length, fused=False):
        super().__init__(width, heads)
        self.fused = fused
        d = width // heads
        if width % heads or d % 2:
            raise ValueError("RoPE needs an even head dimension")
        inv_freq = 10_000 ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)
        theta = torch.outer(torch.arange(length, dtype=torch.float32), inv_freq)
        self.register_buffer("cos", theta.cos(), persistent=False)
        self.register_buffer("sin", theta.sin(), persistent=False)

    def rotate(self, x):
        a, b = x[..., ::2], x[..., 1::2]
        cos, sin = self.cos[: x.shape[-2]], self.sin[: x.shape[-2]]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # RoPE 在计算注意力前按位置旋转查询和键，以相对距离影响注意力分数。
        q, k = self.rotate(q), self.rotate(k)
        if self.fused:
            a = F.scaled_dot_product_attention(q, k, v)
        else:
            a = ((q @ k.transpose(-1, -2)) / (d // self.heads) ** 0.5).softmax(-1) @ v
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
        return x + self.ffn(self.norm2(x))


class RotaryToy(nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.token = copy.deepcopy(initial.token)
        self.norm = copy.deepcopy(initial.norm)
        self.head = copy.deepcopy(initial.head)
        self.blocks = nn.ModuleList()
        for b in initial.blocks:
            block = RotaryBlock(self.token.embedding_dim, b.heads, LENGTH)
            block.load_state_dict(b.state_dict())
            self.blocks.append(block)

    def forward(self, x):
        h = self.token(x)
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h[:, -1]))


def init_manifest(out, args):
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "manifest.json"
    if marker.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    root = Path(__file__).resolve().parents[1]
    sources = source_hash(root)
    for protocol in (
        "docs/protocols/ROUND2_PROTOCOL.md",
        "docs/protocols/ROUND2_ABLATION.md",
    ):
        path = root / protocol
        if path.exists():
            sources[protocol] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in sources:
        destination = out / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, destination)
    save_json(
        marker,
        {
            "settings": vars(args),
            "source_sha256": sources,
            "torch": torch.__version__,
            "platform": platform.platform(),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    )


def run(args):
    torch.set_num_threads(4)
    out = Path(args.out)
    init_manifest(out, args)
    start = time.monotonic()
    pop = Population()
    views = {k: v.to(args.device) for k, v in pop.views.items()}
    for seed in args.seeds:
        torch.manual_seed(seed)
        base = TinyDenoiser()
        # 三组共享非位置参数的初值。abs02 将绝对位置嵌入放大十倍，rope 改用旋转位置编码。
        for kind in ("abs002", "abs02", "rope"):
            model = RotaryToy(base) if kind == "rope" else copy.deepcopy(base)
            if kind == "abs02":
                with torch.no_grad():
                    model.position.mul_(10)
            model = model.to(args.device)
            stats = train(
                model,
                pop,
                views,
                args.steps,
                0.002,
                args.device,
                checkpoints={100, 300} & set(range(args.steps + 1)),
                probe_at={args.steps},
                log_path=out / "training.jsonl",
                label=f"{kind}/seed{seed}",
                cosine=True,
            )
            stats["diagnostic"] = diagnose(model, pop, args.device)
            save_json(out / f"{kind}-{seed}.json", stats)
            torch.save(
                {"state_dict": model.cpu().state_dict(), "kind": kind, "seed": seed},
                out / f"{kind}-{seed}.pt",
            )
    save_json(out / "completed.json", {"wall_seconds": time.monotonic() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    run(parser.parse_args())
