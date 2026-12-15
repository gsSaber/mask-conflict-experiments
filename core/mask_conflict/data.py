from dataclasses import dataclass
from itertools import product

import torch

MASK, PRIOR, EVIDENCE, NUISANCE, QUERY, OFFSET = 1, 2, 3, 4, 5, 6
CLASSES, LENGTH, VOCAB = 4, 9, 10


def likelihood(value: int, target: int, reliability: float) -> float:
    return reliability if value == target else (1 - reliability) / (CLASSES - 1)


def sequence(s: int, e: int, d: int, swap: int, regime: str) -> list[int]:
    evidence = [EVIDENCE, OFFSET + e if regime == "A" else MASK]
    nuisance = [NUISANCE, MASK if regime == "A" else OFFSET + d]
    middle = nuisance + evidence if swap else evidence + nuisance
    return [0, PRIOR, OFFSET + s, *middle, QUERY, MASK]


@dataclass
class View:
    x: torch.Tensor
    posterior: torch.Tensor
    weight: torch.Tensor

    def to(self, device: str) -> "View":
        return View(
            self.x.to(device), self.posterior.to(device), self.weight.to(device)
        )

    @property
    def entropy(self) -> float:
        p, w = self.posterior.cpu().double(), self.weight.cpu().double()
        return float(-(w[:, None] * p * p.clamp_min(1e-30).log()).sum())


class Population:
    """Exact joint enumeration; duplicate observed contexts are marginalized."""

    def __init__(
        self, evidence_reliability: float = 0.95, prior_reliability: float = 0.75
    ):
        self.evidence_reliability = evidence_reliability
        self.prior_reliability = prior_reliability
        grouped = {"A": {}, "B": {}}
        raw_a, raw_b, labels, weights = [], [], [], []
        for y, s, e, d, swap in product(
            range(4), range(4), range(4), range(4), range(2)
        ):
            w = (
                likelihood(s, y, prior_reliability)
                * likelihood(e, y, evidence_reliability)
                / (4 * 4 * 2)
            )
            labels.append(y)
            weights.append(w)
            for regime, raw in (("A", raw_a), ("B", raw_b)):
                x = tuple(sequence(s, e, d, swap, regime))
                raw.append(x)
                grouped[regime].setdefault(x, [0.0] * 4)[y] += w
        self.views = {}
        for regime, values in grouped.items():
            x = torch.tensor(list(values), dtype=torch.long)
            joint = torch.tensor(list(values.values()), dtype=torch.float64)
            weight = joint.sum(-1)
            self.views[regime] = View(
                x, (joint / weight[:, None]).float(), weight.float()
            )
        self.raw_a = torch.tensor(raw_a)
        self.raw_b = torch.tensor(raw_b)
        self.labels = torch.tensor(labels)
        self.raw_weights = torch.tensor(weights, dtype=torch.float64)

    def sample_pairs(self, count: int, generator: torch.Generator, device: str) -> View:
        idx = torch.multinomial(
            self.raw_weights, count, replacement=True, generator=generator
        )
        x = torch.cat([self.raw_a[idx], self.raw_b[idx]])
        y = torch.cat([self.labels[idx], self.labels[idx]])
        posterior = torch.nn.functional.one_hot(y, 4).float()
        return View(x, posterior, torch.full((2 * count,), 1 / (2 * count))).to(device)


def combine(a: View, b: View) -> View:
    return View(
        torch.cat([a.x, b.x]),
        torch.cat([a.posterior, b.posterior]),
        torch.cat([a.weight, b.weight]) / 2,
    )
