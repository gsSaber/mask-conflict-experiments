"""Portable, read-only-weight inference for the pinned MDLM and DiffuGPT releases."""

import hashlib
import math

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

REVISIONS = {
    "mdlm": ("kuleshov-group/mdlm-owt", "d0958fa851335ece6c15260ce0025f030673c0fb"),
    "diffugpt": (
        "diffusionfamily/diffugpt-s",
        "391d9850148c0beda355a8874bea958a40164c74",
    ),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class LowRank(nn.Module):
    def __init__(self, outputs, rank=8):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, 768))
        self.b = nn.Parameter(torch.zeros(outputs, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.rank = rank

    def forward(self, x):
        return F.linear(F.linear(x, self.a), self.b) * (16 / self.rank)


class Adapter(nn.Module):
    def __init__(self, rank=8):
        super().__init__()
        self.qkv = LowRank(2304, rank)
        self.out = LowRank(768, rank)


class Denoiser:
    """Reexpress released inference in PyTorch SDPA, with no remote code execution."""

    width, heads, layers = 768, 12, 12

    def __init__(self, kind, path, device):
        self.kind, self.device = kind, device
        self.w = {
            k: v.to(device=device, dtype=torch.float32)
            for k, v in load_file(str(path)).items()
        }
        self.used = set()
        self.md = kind == "mdlm"
        if self.md:
            self.embed = self.take("backbone.vocab_embed.embedding")
            self.head = self.take("backbone.output_layer.linear.weight")
            self.bias = self.take("backbone.output_layer.linear.bias")[:-1]
            self.head = self.head[:-1]  # absorbing state is not a clean-token output
            self.freq = self.take("backbone.rotary_emb.inv_freq")
            t0 = torch.cat(
                (torch.ones(128, device=device), torch.zeros(128, device=device))
            )
            k = "backbone.sigma_map.mlp."
            c = F.silu(F.linear(t0, self.take(k + "0.weight"), self.take(k + "0.bias")))
            c = F.silu(F.linear(c, self.take(k + "2.weight"), self.take(k + "2.bias")))
            self.mods = [self.mod(f"backbone.blocks.{i}.", c, 6) for i in range(12)]
            self.final = self.mod("backbone.output_layer.", c, 2)
            assert self.head.shape == (50257, 768)
        else:
            self.embed = self.take("embed_tokens.weight")
            self.head = (
                self.take("lm_head.weight")
                if "lm_head.weight" in self.w
                else self.embed
            )
            self.bias = None
            self.position = self.take("denoise_model.wpe.weight")
        with torch.no_grad():
            self.hidden(torch.zeros((1, 3), dtype=torch.long, device=device))
            self.decode(
                self.hidden(torch.zeros((1, 3), dtype=torch.long, device=device))[:, -1]
            )
        missing = set(self.w) - self.used
        if missing:
            raise ValueError(f"Unused checkpoint tensors: {missing}")
        self.count = sum(t.numel() for t in self.w.values())

    def take(self, k):
        self.used.add(k)
        return self.w[k]

    def mod(self, prefix, c, groups):
        key = prefix + "adaLN_modulation."
        return F.linear(c, self.take(key + "weight"), self.take(key + "bias")).chunk(
            groups
        )

    def linear(self, x, k, bias=True, conv=False):
        w = self.take(k + ".weight")
        return F.linear(x, w.T if conv else w, self.take(k + ".bias") if bias else None)

    def norm(self, x, k, bias=True):
        return F.layer_norm(
            x,
            (768,),
            self.take(k + ".weight"),
            self.take(k + ".bias") if bias else None,
        )

    def block(self, x, i, adapter=None, mask=None):
        b, n, _ = x.shape
        if self.md:
            k = f"backbone.blocks.{i}."
            s1, a1, g1, s2, a2, g2 = self.mods[i]
            h = self.norm(x, k + "norm1", False) * (1 + a1) + s1
            qkv = self.linear(h, k + "attn_qkv", False)
        else:
            k = f"denoise_model.h.{i}."
            h = self.norm(x, k + "ln_1")
            qkv = self.linear(h, k + "attn.c_attn", conv=True)
        if adapter is not None:
            qkv = qkv + adapter.qkv(h)
        q, key, v = qkv.reshape(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
        if self.md:
            theta = torch.arange(n, device=x.device, dtype=x.dtype)[:, None] * self.freq
            theta = torch.cat((theta, theta), dim=-1)

            def rope(t):
                l, r = t.chunk(2, dim=-1)
                return t * theta.cos() + torch.cat((-r, l), dim=-1) * theta.sin()

            q, key = rope(q), rope(key)
        h = F.scaled_dot_product_attention(
            q.contiguous(), key.contiguous(), v.contiguous(), attn_mask=mask
        )
        h = h.transpose(1, 2).reshape(b, n, 768)
        out = self.linear(
            h, k + ("attn_out" if self.md else "attn.c_proj"), not self.md, not self.md
        )
        if adapter is not None:
            out = out + adapter.out(h)
        if self.md:
            x = x + g1 * out
            m = self.norm(x, k + "norm2", False) * (1 + a2) + s2
            return x + g2 * self.linear(
                F.gelu(self.linear(m, k + "mlp.0"), approximate="tanh"), k + "mlp.2"
            )
        x = x + out
        m = self.linear(self.norm(x, k + "ln_2"), k + "mlp.c_fc", conv=True)
        return x + self.linear(
            F.gelu(m, approximate="tanh"), k + "mlp.c_proj", conv=True
        )

    def mask(self, lens, length):
        return (torch.arange(length, device=self.device)[None, :] < lens[:, None])[
            :, None, None, :
        ]

    def hidden(self, x, lens=None, stop=12):
        h = F.embedding(x, self.embed)
        if not self.md:
            h = h + self.position[: x.shape[1]]
        m = None if lens is None else self.mask(lens, x.shape[1])
        for i in range(stop):
            h = self.block(h, i, mask=m)
        return h

    def features(self, h):
        if self.md:
            shift, scale = self.final
            return (
                self.norm(h, "backbone.output_layer.norm_final", False) * (1 + scale)
                + shift
            )
        return self.norm(h, "denoise_model.ln_f")

    def decode(self, h, vocab=None):
        h = self.features(h)
        if vocab is None:
            return F.linear(h, self.head, self.bias)
        # Candidate IDs differ by text domain.
        w = F.embedding(vocab, self.head)
        bias = 0 if self.bias is None else self.bias[vocab]
        return (w * h[:, None]).sum(-1) + bias

    def suffix(self, h, lens, index, adapter, vocab=None):
        m = self.mask(lens, h.shape[1])
        h = self.block(h, 11, adapter=adapter, mask=m)
        return self.decode(h[torch.arange(len(h), device=h.device), index], vocab)
