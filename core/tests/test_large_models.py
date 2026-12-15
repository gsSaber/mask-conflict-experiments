"""Dataset-independent alignment and exposure checks for the large checkpoints."""

from types import SimpleNamespace

import numpy as np
from torch import nn

from large_models.runtime import logits_at_target, masked_view
from large_models.training import corrupt


def question(clean):
    return {
        "variants": [
            {
                "clean": clean,
                "spans": {"0": [1, 3], "1": [3, 4], "2": [4, 6], "3": [6, 8]},
            }
        ]
    }


def test_chat_boundaries_are_protected_even_when_tokenizer_omits_them():
    tk = SimpleNamespace(
        all_special_ids=[151643, 151666],
        added_tokens_decoder={
            151644: SimpleNamespace(special=True),
            151645: SimpleNamespace(special=True),
        },
    )
    clean = [151644, 3, 4, 5, 151645, 9, 151644, 21, 17]
    rng = np.random.default_rng(77)
    seen = np.zeros(len(clean), dtype=bool)
    for _ in range(40):
        _, noisy, selected, count, _ = corrupt(question(clean), tk, rng)
        assert count == 6
        assert (noisy[selected] == 151666).all()
        seen |= selected.any(axis=0)
    assert seen.tolist() == [False, True, True, True, False, True, False, True, True]


class EchoBackbone(nn.Module):
    def forward(self, tokens, attention_mask, **kwargs):
        return SimpleNamespace(last_hidden_state=tokens.unsqueeze(-1).float())


def test_answer_alignment_on_mixed_length_padded_batch():
    rows = [
        question([0, 30, 31, 32, 33, 34, 35, 36, 99]),
        question([0, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 99]),
    ]
    for kind, expected in [("Dream", [36, 49]), ("illada", [5, 5])]:
        model = SimpleNamespace(
            model=EchoBackbone(),
            device="cpu",
            config=SimpleNamespace(model_type=kind),
            get_output_embeddings=lambda: nn.Identity(),
        )
        assert logits_at_target(model, rows, 0, "A", 0).flatten().tolist() == expected
    for row in rows:
        assert [masked_view(row, 0, c, 151666).count(151666) for c in "ABC"] == [
            3,
            3,
            3,
        ]
