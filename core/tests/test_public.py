from pathlib import Path

import pytest
import torch

from mask_conflict.optimizer_controls import merge

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "results" / "pretrained-assets"


def test_pcgrad_preserves_cooperative_and_cancels_opposed_directions():
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([0.0, 2.0])
    assert torch.equal(merge(a, b, True)[0], (a + b) / 2)
    assert torch.equal(merge(a, -2 * a, True)[0], torch.zeros_like(a))


@pytest.mark.parametrize("kind", ["mdlm", "diffugpt"])
def test_public_pairs_and_full_vocab_copy_cloze(kind):
    pytest.importorskip("tokenizers")
    from mask_conflict.public_data import get_tokenizer, natural, templated

    if not all(
        p.is_file()
        for p in (ASSETS / kind / "tokenizer.json", ASSETS / "lambada.jsonl")
    ):
        pytest.skip("Optional pinned experiment assets are absent")
    t, mask = get_tokenizer(ASSETS, kind)
    for r in templated(128, "test", [2, 3], t, mask, 739):
        a, b, c = r["x"]
        j = r["index"]
        assert a[j] == b[j] == c[j] == mask
        assert a.count(mask) == b.count(mask) == c.count(mask) == 2
        assert sum(v != w for v, w in zip(a, b, strict=True)) == 2
        assert sum(v != w for v, w in zip(a, c, strict=True)) == 1
        assert len(r["c"]) == len(set(r["c"])) == 4
    rows = natural(ASSETS / "lambada.jsonl", t, mask)
    assert len(rows) == len({x["id"] for x in rows}) == 2323
    for r in rows[:576]:
        a, b, c = r["x"]
        assert [x.count(r["y"]) for x in (a, b, c)] == [1, 0, 1]
        assert [x.count(mask) for x in (a, b, c)] == [2, 2, 2]
