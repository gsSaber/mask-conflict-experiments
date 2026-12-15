"""Native SDPA forward for the pinned full-attention Tiny-A2D Qwen3 checkpoint."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F

from .public_model import Denoiser

REPO = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
REV = "c8d24a3f4adaeef46881b450e1bf7d1005203bd7"


class QwenMDLM(Denoiser):
    md = True  # same-position denoiser; the prefix implementation below is distinct
    kind = "qwen"
    layers, cache_layers = 28, 27
    width, heads = 1024, 16
    pad_id = 151643
    probe_keys = tuple(f"model.layers.27.self_attn.{a}_proj.weight" for a in "qkvo")

    def __init__(self, path, device):
        self.device = device
        self.w = {
            k: v.to(device=device, dtype=torch.float32)
            for k, v in load_file(str(path)).items()
        }
        self.embed = self.w["model.embed_tokens.weight"]
        self.head = self.w.get("lm_head.weight", self.embed)
        self.bias = None
        self.freq = 1_000_000 ** (
            -torch.arange(0, 128, 2, device=device, dtype=torch.float32) / 128
        )
        self.count = sum(x.numel() for x in self.w.values())
        needed = {"model.embed_tokens.weight", "model.norm.weight"}
        for i in range(self.layers):
            k = f"model.layers.{i}."
            needed.update(
                k + n + ".weight"
                for n in [
                    "input_layernorm",
                    "post_attention_layernorm",
                    "self_attn.q_norm",
                    "self_attn.k_norm",
                ]
            )
            needed.update(k + f"self_attn.{n}_proj.weight" for n in "qkvo")
            needed.update(k + f"mlp.{n}_proj.weight" for n in ["gate", "up", "down"])
        if needed - set(self.w) or set(self.w) - needed - {"lm_head.weight"}:
            raise ValueError(
                (needed - set(self.w), set(self.w) - needed - {"lm_head.weight"})
            )

    def rms(self, x, name):
        return F.rms_norm(x, (x.shape[-1],), self.w[name + ".weight"], eps=1e-6)

    def linear(self, x, name):
        return F.linear(x, self.w[name + ".weight"])

    def block(self, x, i, adapter=None, mask=None):
        if adapter is not None:
            raise ValueError("Only the native matrices are updated")
        b, n, _ = x.shape
        k = f"model.layers.{i}."
        p = k + "self_attn."
        h = self.rms(x, k + "input_layernorm")
        q = self.rms(
            self.linear(h, p + "q_proj").view(b, n, 16, 128), p + "q_norm"
        ).transpose(1, 2)
        keys = self.rms(
            self.linear(h, p + "k_proj").view(b, n, 8, 128), p + "k_norm"
        ).transpose(1, 2)
        v = self.linear(h, p + "v_proj").view(b, n, 8, 128).transpose(1, 2)
        theta = torch.arange(n, device=x.device, dtype=x.dtype)[:, None] * self.freq
        theta = torch.cat((theta, theta), dim=-1)
        co, si = theta.cos(), theta.sin()

        def rotate(t):
            a, b = t.chunk(2, dim=-1)
            return t * co + torch.cat((-b, a), dim=-1) * si

        h = F.scaled_dot_product_attention(
            rotate(q).contiguous(),
            rotate(keys).repeat_interleave(2, dim=1).contiguous(),
            v.repeat_interleave(2, dim=1).contiguous(),
            attn_mask=mask,
        )
        x = x + self.linear(h.transpose(1, 2).reshape(b, n, 2048), p + "o_proj")
        h = self.rms(x, k + "post_attention_layernorm")
        return x + self.linear(
            F.silu(self.linear(h, k + "mlp.gate_proj"))
            * self.linear(h, k + "mlp.up_proj"),
            k + "mlp.down_proj",
        )

    def hidden(self, x, lens=None, stop=None):
        h = F.embedding(x, self.embed)
        m = None if lens is None else self.mask(lens, x.shape[1])
        for i in range(self.layers if stop is None else stop):
            h = self.block(h, i, mask=m)
        return h

    def features(self, h):
        return self.rms(h, "model.norm")

    def suffix(self, h, lens, index, adapter, vocab=None):
        h = self.block(
            h, self.cache_layers, adapter=adapter, mask=self.mask(lens, h.shape[1])
        )
        return self.decode(h[torch.arange(len(h), device=h.device), index], vocab)


def get_qwen_tokens(assets):
    tk = Tokenizer.from_file(str(Path(assets) / "qwen" / "tokenizer.json"))
    mask = tk.token_to_id("<|mask|>")
    if mask is None:
        raise ValueError("Missing Tiny-A2D mask ID")
    return tk, mask
