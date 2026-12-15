"""Attention-only rank-eight LoRA for the continuation experiments."""

import math

import torch
from torch import nn


class LoRA(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.a = nn.Linear(
            base.in_features,
            rank,
            bias=False,
            device=base.weight.device,
            dtype=torch.float32,
        )
        self.b = nn.Linear(
            rank,
            base.out_features,
            bias=False,
            device=base.weight.device,
            dtype=torch.float32,
        )
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)
        self.scale = alpha / rank

    def forward(self, x):
        y = self.base(x)
        return y + (self.scale * self.b(self.a(x.float()))).to(y.dtype)


def attach(model):
    model.requires_grad_(False)
    names = [
        name
        for name, m in model.named_modules()
        if isinstance(m, nn.Linear)
        and ".self_attn." in name
        and name.rsplit(".", 1)[-1] in ("q_proj", "k_proj", "v_proj", "o_proj")
    ]
    assert len(names) == model.config.num_hidden_layers * 4, names
    for name in names:
        parent, field = name.rsplit(".", 1)
        module = model.get_submodule(parent)
        setattr(module, field, LoRA(getattr(module, field)))
    return names, [p for p in model.parameters() if p.requires_grad]
