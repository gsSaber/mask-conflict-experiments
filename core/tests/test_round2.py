from itertools import combinations

import numpy as np
import torch

from mask_conflict.position import RotaryBlock
from mask_conflict.text_data import (
    ID,
    MASK,
    NAMES,
    NEW_LAYOUTS,
    TRAIN_LAYOUTS,
    counterfactual,
    draw,
    pair_splits,
    role_indices,
)
from mask_conflict.text_experiment import TextModel, transfer_probe


def test_held_out_pairs_layouts_and_evidence_roles():
    splits = pair_splits()
    for a, b in combinations(splits.values(), 2):
        assert set(map(tuple, a)).isdisjoint(map(tuple, b))
    assert set(splits["train"].flatten()) == set(range(len(NAMES)))
    assert set(NEW_LAYOUTS).isdisjoint(TRAIN_LAYOUTS)
    batch = draw(128, np.random.default_rng(6), splits["test"], NEW_LAYOUTS)
    a, b = batch.x
    assert (a.eq(MASK).sum(1) == 2).all() and (b.eq(MASK).sum(1) == 2).all()
    assert (a[:, -1] == MASK).all() and (b[:, -1] == MASK).all()
    assert ((a != b).sum(1) == 2).all()
    assert a.gather(1, role_indices(a, "role").argmax(-1, keepdim=True)).ne(MASK).all()
    assert b.gather(1, role_indices(b, "role").argmax(-1, keepdim=True)).eq(MASK).all()
    changed = counterfactual(a)
    assert torch.equal(counterfactual(changed), a)
    assert torch.equal(changed.eq(MASK), a.eq(MASK))
    assert (
        changed.gather(1, role_indices(changed, "role").argmax(-1, keepdim=True))
        .eq(MASK)
        .all()
    )
    assert torch.equal(a[:, 24], changed[:, 24])
    assert torch.allclose(batch.posterior[0].sum(-1), torch.ones(128))
    assert torch.allclose(batch.posterior[1].max(-1).values, torch.full((128,), 0.75))
    reports = (a[:, 6:21:4] == ID["reports"]).nonzero()[:, 1].reshape(-1, 2)
    assert set(map(tuple, reports.tolist())) == set(NEW_LAYOUTS)


def test_rotary_attention_dot_depends_on_relative_offset():
    block = RotaryBlock(16, 2, 8)
    q = torch.randn(1, 2, 1, 8).expand(-1, -1, 8, -1)
    k = torch.randn_like(q[:, :, :1]).expand_as(q)
    qr, kr = block.rotate(q), block.rotate(k)
    left = (qr[:, :, :6] * kr[:, :, 2:]).sum(-1)
    assert torch.allclose(left, left[:, :, :1].expand_as(left), atol=2e-6)


def test_branch_start_and_probe_restoration():
    torch.set_num_threads(2)
    rng = np.random.default_rng(3)
    pairs = pair_splits()
    probe = draw(12, rng, pairs["probe"], NEW_LAYOUTS)
    test = draw(12, rng, pairs["test"], NEW_LAYOUTS)
    model = TextModel()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        start = model(test.x[0])
        for scheme in ("role", "sham"):
            model.scheme = scheme
            assert torch.equal(model(test.x[0]), start)
    model.scheme = "shared"
    result = transfer_probe(model, probe, test)
    assert set(result) == {"posterior_gradients", "hard_gradients", "updates"}
    for row in result["updates"]:
        assert abs(row["descent"]["actual_norm"] - row["requested_norm"]) < 1e-6
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
