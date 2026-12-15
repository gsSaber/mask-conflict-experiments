"""Paired hard-label records with independently held-out source pairs and layouts."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

COLORS = ("red", "blue", "green", "white")
NAMES = (
    "ava",
    "ben",
    "cara",
    "dan",
    "ella",
    "finn",
    "gia",
    "hugo",
    "iris",
    "jo",
    "kai",
    "lia",
    "max",
    "nia",
    "omar",
    "pia",
    "quin",
    "rae",
    "sam",
    "tess",
)
WORDS = (
    (
        "[MASK]",
        "usual",
        "color",
        "is",
        ".",
        "reports",
        "the",
        "room",
        "quiet",
        "file",
        "open",
        "question",
        ":",
        "trust",
        "answer",
    )
    + COLORS
    + NAMES
)
ID = {s: i for i, s in enumerate(WORDS)}
MASK = ID["[MASK]"]
LENGTH = 29
TRAIN_LAYOUTS = ((0, 1), (1, 2), (2, 3), (0, 3))
NEW_LAYOUTS = ((0, 2), (1, 3))


def pair_splits():
    pairs = np.array(list(combinations(range(len(NAMES)), 2)))
    pairs = np.random.default_rng(7621).permutation(pairs)
    return dict(
        zip(("train", "val", "probe", "test"), np.split(pairs, (114, 133, 152)))
    )


@dataclass
class TextBatch:
    x: torch.Tensor  # [2, examples, length] ordered A, B
    y: torch.Tensor  # same hard label in both views
    posterior: torch.Tensor  # used only for measurement/probe, not for model training

    def to(self, device):
        return TextBatch(
            self.x.to(device), self.y.to(device), self.posterior.to(device)
        )

    def chunk(self, index):
        return TextBatch(self.x[:, index], self.y[index], self.posterior[:, index])


def role_indices(x, scheme):
    """Derive routing tags from visible tokens, without a target or condition ID."""
    slots = x[:, 5:21].reshape(-1, 4, 4)
    reports = slots[:, :, 1] == ID["reports"]
    if scheme == "role":
        tags = 1 + (slots[:, :, 0] == x[:, 24, None]).long()
    elif scheme == "sham":
        tags = reports.long().cumsum(dim=1).clamp(max=2)
    elif scheme == "shared":
        tags = torch.zeros_like(reports, dtype=torch.long)
    else:
        raise ValueError(scheme)
    tags = tags * reports
    # Only the color position in a report receives a tag.
    ids = torch.stack(
        (torch.zeros_like(tags), torch.zeros_like(tags), tags, torch.zeros_like(tags)),
        dim=-1,
    ).flatten(1)
    zeros = torch.zeros_like(x)
    return torch.cat((zeros[:, :5], ids, zeros[:, 21:]), dim=1)


def draw(n, rng, pairs, layouts=TRAIN_LAYOUTS, reliability=0.95):
    rows = np.arange(n)
    names = pairs[rng.integers(len(pairs), size=n)].copy()
    swap = rng.random(n) < 0.5
    names[swap] = names[swap, ::-1]
    names += ID[NAMES[0]]
    slots = np.asarray(layouts)[rng.integers(len(layouts), size=n)].copy()
    swap = rng.random(n) < 0.5
    slots[swap] = slots[swap, ::-1]
    y = rng.integers(4, size=n)

    def signal(accuracy):
        wrong = (y + rng.integers(1, 4, size=n)) % 4
        return np.where(rng.random(n) < accuracy, y, wrong)

    s, e, d = signal(0.75), signal(reliability), rng.integers(4, size=n)
    x = np.empty((n, LENGTH), dtype=np.int64)
    x[:, :5] = [ID["usual"], ID["color"], ID["is"], 0, ID["."]]
    x[:, 3] = ID[COLORS[0]] + s
    x[:, 21:] = [
        ID["question"],
        ID[":"],
        ID["trust"],
        0,
        ID["."],
        ID["answer"],
        ID[":"],
        MASK,
    ]
    x[:, 24] = names[:, 0]
    body = x[:, 5:21].reshape(n, 4, 4)
    body[:] = [ID["the"], ID["room"], ID["is"], ID["quiet"]]
    for i in range(2):
        body[rows, slots[:, i], 0] = names[:, i]
        body[rows, slots[:, i], 1] = ID["reports"]
        body[rows, slots[:, i], 2] = ID[COLORS[0]] + (e if i == 0 else d)
        body[rows, slots[:, i], 3] = ID["."]
    fillers = (np.arange(4)[None, :] != slots[:, 0, None]) & (
        np.arange(4)[None, :] != slots[:, 1, None]
    )
    f = np.nonzero(fillers)[1].reshape(n, 2)
    j = rng.integers(2, size=n)
    body[rows, f[rows, j], :] = [ID["the"], ID["file"], ID["is"], ID["open"]]
    xa, xb = x.copy(), x.copy()
    xa[rows, 7 + 4 * slots[:, 1]] = MASK
    xb[rows, 7 + 4 * slots[:, 0]] = MASK

    labels = np.arange(4)[None, :]
    prior = np.where(s[:, None] == labels, 0.75, 0.25 / 3)
    posterior = prior * np.where(
        e[:, None] == labels, reliability, (1 - reliability) / 3
    )
    posterior /= posterior.sum(axis=-1, keepdims=True)
    return TextBatch(
        torch.from_numpy(np.stack((xa, xb))),
        torch.from_numpy(y),
        torch.from_numpy(np.stack((posterior, prior)).astype(np.float32)),
    )


def counterfactual(x):
    """Swap only the two report names, leaving the query, colors and masks fixed."""
    out = x.clone()
    names = out[:, 5:21:4]
    reports = out[:, 6:21:4] == ID["reports"]
    # Both report names are distinct; their sum minus one yields the other.
    both = (names * reports).sum(dim=1, keepdim=True)
    names.copy_(torch.where(reports, both - names, names))
    return out
