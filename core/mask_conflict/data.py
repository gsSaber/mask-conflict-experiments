from dataclasses import dataclass
from itertools import product

import torch

MASK, PRIOR, EVIDENCE, NUISANCE, QUERY, OFFSET = 1, 2, 3, 4, 5, 6
CLASSES, LENGTH, VOCAB = 4, 9, 10


def likelihood(value: int, target: int, reliability: float) -> float:
    return reliability if value == target else (1 - reliability) / (CLASSES - 1)


# 两种输入都保留初步估计 s 和两个身份标记。A 只显示可靠报告 e，B 只显示随机报告 d。
def sequence(s: int, e: int, d: int, swap: int, regime: str) -> list[int]:
    evidence = [EVIDENCE, OFFSET + e if regime == "A" else MASK]
    nuisance = [NUISANCE, MASK if regime == "A" else OFFSET + d]
    # 两个来源的先后顺序随机，避免把“谁可信”编码成固定的位置。最后一个遮挡处始终是预测目标。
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
        # 四个答案、三条各有四种取值的线索和两种排列，共 512 种底层情况。
        for y, s, e, d, swap in product(
            range(4), range(4), range(4), range(4), range(2)
        ):
            # 给定真值 y，初步估计和可靠报告独立。分母的三个因子对应真值、随机报告、排列的等概率抽取。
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
                # 遮挡后不同情况可能呈现同一输入 x，按真值累加联合概率才能得到正确的条件分布。
                grouped[regime].setdefault(x, [0.0] * 4)[y] += w
        self.views = {}
        for regime, values in grouped.items():
            x = torch.tensor(list(values), dtype=torch.long)
            joint = torch.tensor(list(values.values()), dtype=torch.float64)
            # 每个视图最终有 32 种输入。行和是该输入的出现概率，行内归一化得到四个答案的后验概率。
            weight = joint.sum(-1)
            self.views[regime] = View(
                x, (joint / weight[:, None]).float(), weight.float()
            )
        self.raw_a = torch.tensor(raw_a)
        self.raw_b = torch.tensor(raw_b)
        self.labels = torch.tensor(labels)
        self.raw_weights = torch.tensor(weights, dtype=torch.float64)

    def sample_pairs(self, count: int, generator: torch.Generator, device: str) -> View:
        # 抽样对照只抽一次索引，让同一道题的两个版本共享真值和初步估计。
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
