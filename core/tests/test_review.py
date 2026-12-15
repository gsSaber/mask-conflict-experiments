from pathlib import Path

import numpy as np
import pytest
import torch

from mask_conflict.gradient_moments import moments
from mask_conflict.learned_role import report_labels
from mask_conflict.role_scramble import scramble, shortcut
from mask_conflict.text_data import MASK, draw, pair_splits


def test_paired_moment_decomposition_and_repair():
    a = torch.tensor([[3.0, 1.0], [-4.0, 1.0], [3.0, 1.0], [-4.0, 1.0]])
    b = torch.tensor([[3.0, 0.0], [-2.0, 0.0], [3.0, 0.0], [-2.0, 0.0]])
    d = moments(a, b, 1)
    assert d["paired_mean"] == pytest.approx(8.5) and d[
        "mean_gradient_dot"
    ] == pytest.approx(-0.25)
    assert d["repaired_negative"] > d["paired_negative"]
    assert d["paired_covariance_proxy"] == pytest.approx(8.75)


def test_scramble_removes_source_agreement_shortcut_without_masking_identity():
    batch = draw(4096, np.random.default_rng(7001), pair_splits()["probe"])
    y = scramble(batch.x, np.random.default_rng(33))
    assert torch.equal(y == MASK, batch.x == MASK)
    unchanged = [i for i in range(29) if i not in (3, 7, 11, 15, 19)]
    assert torch.equal(y[:, :, unchanged], batch.x[:, :, unchanged])
    one = report_labels(batch.x.flatten(0, 1))
    two = report_labels(y.flatten(0, 1))
    assert all(torch.equal(a, b) for a, b in zip(one, two, strict=True))
    assert shortcut(batch) == pytest.approx(0.733, abs=0.02)


def test_natural_annotation_controls_and_disjoint_titles():
    pytest.importorskip("pyarrow")
    from mask_conflict.annotated_evidence import build, get_qwen_tokens
    from mask_conflict.public_data import get_tokenizer

    root = Path(__file__).resolve().parents[1] / "results" / "pretrained-assets"
    if (
        not (root / "hotpot" / "dev.parquet").exists()
        or not (root / "qwen" / "tokenizer.json").exists()
    ):
        pytest.skip("Optional public assets absent")
    models = {k: (*get_tokenizer(root, k), 50256) for k in ("mdlm", "diffugpt")} | {
        "qwen": (*get_qwen_tokens(root), 151643)
    }
    sets, _ = build(root / "hotpot" / "dev.parquet", models)
    titles = {
        p: {title for r in rows for title in r["qwen"]["titles"]}
        for p, rows in sets.items()
    }
    assert titles["probe"].isdisjoint(titles["test"])
    for records in sets.values():
        for k, (tok, mask, _) in models.items():
            ys = []
            for group in records:
                r = group[k]
                ys.append(r["y_class"])
                for v in r["x"]:
                    assert v.count(mask) == r["mask_count"] and v[r["index"]] == mask
                    assert set(r["c"]).isdisjoint(v)
            assert sum(ys) * 2 == len(ys)
