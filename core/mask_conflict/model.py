import copy
import math

import torch
from torch import nn

from .data import CLASSES, EVIDENCE, LENGTH, MASK, NUISANCE, OFFSET, VOCAB


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Explicit attention keeps the tiny diagnostic portable across MPS/CPU/CUDA.
        a = ((q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads)).softmax(-1)
        h = (a @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(h)
        return x + self.ffn(self.norm2(x))


class TinyDenoiser(nn.Module):
    def __init__(self, width=48, layers=2, heads=4, routing="shared"):
        super().__init__()
        self.routing = routing
        self.token = nn.Embedding(VOCAB, width)
        self.position = nn.Parameter(torch.randn(LENGTH, width) * 0.02)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, CLASSES)
        if routing != "shared":
            self.head2 = copy.deepcopy(self.head)

    def forward(self, x):
        h = self.token(x) + self.position
        if getattr(self, "tagging", "none") != "none":
            ids = torch.zeros_like(x)
            if self.tagging == "semantic":
                ids[:, 1:] = (x[:, :-1] == EVIDENCE).long() + 2 * (
                    x[:, :-1] == NUISANCE
                ).long()
            elif self.tagging == "position":
                ids[:, 4], ids[:, 6] = 1, 2
            else:
                raise ValueError(self.tagging)
            h = h + self.role_embedding(ids)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h[:, -1])
        first = self.head(h)
        if self.routing == "shared":
            return first
        if self.routing == "visibility":
            evidence_pos = (x == EVIDENCE).long().argmax(-1) + 1
            route = x.gather(1, evidence_pos[:, None]).squeeze(1) == MASK
        elif self.routing == "sham":
            route = ((x[:, 2] - OFFSET) % 2).bool()
        else:
            raise ValueError(self.routing)
        return torch.where(route[:, None], self.head2(h), first)


def branch_model(model: TinyDenoiser, routing: str) -> TinyDenoiser:
    result = copy.deepcopy(model)
    result.routing = routing
    if routing != "shared":
        result.head2 = copy.deepcopy(result.head)
    return result


def branch_with_roles(model: TinyDenoiser, tagging: str) -> TinyDenoiser:
    result = copy.deepcopy(model)
    result.tagging = tagging
    width = model.token.embedding_dim
    result.role_embedding = nn.Embedding(3, width, padding_idx=0).to(
        model.position.device
    )
    nn.init.zeros_(result.role_embedding.weight)
    return result
