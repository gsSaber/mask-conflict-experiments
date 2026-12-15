import numpy as np
import pytest
import torch

from mask_conflict.data import Population
from mask_conflict.mixture_prediction import exact_inputs, total_variation
from mask_conflict.source_policy_analysis import policy_gain, score
from mask_conflict.source_policy_data import examples


def test_equal_pooled_oracle_with_unequal_true_A_posteriors():
    left = exact_inputs(Population(0.95), 0.5, 0.95)
    right = exact_inputs(Population(0.75), 0.7, 0.75)
    for name in "AB":
        x1, _, b1, _ = left[name]
        x2, _, b2, _ = right[name]
        assert torch.equal(x1, x2)
        assert torch.allclose(b1, b2, rtol=0, atol=1e-12)
    assert total_variation(left["A"][1], right["A"][1]) == pytest.approx(
        0.29865155, abs=1e-6
    )
    assert total_variation(left["B"][1], right["B"][1]) < 1e-7


@pytest.mark.parametrize("same", [False, True])
def test_swap_changes_only_aliases_and_correctly_updates_gold(same):
    second = "1981" if same else "1972"
    row = {
        "pages": [
            {"year": "1981", "text": "Alice (born 1981) is a writer."},
            {"year": second, "text": f"Ben (born {second}) is a painter."},
        ],
        "aliases": ["A", "B"],
        "targets": [0, 1],
        "agree": same,
        "foil": "1975",
    }
    rows = examples(row, "train")
    for before, order, swapped in zip(rows[2:4], rows[4:6], rows[6:8], strict=True):
        left = before[0].splitlines()
        moved = order[0].splitlines()
        right = swapped[0].splitlines()
        assert moved[:2] == left[:2][::-1]
        assert left[2:] == moved[2:] == right[2:]
        assert [t.split(": ", 1)[1] for t in left[:2]] == [
            t.split(": ", 1)[1] for t in right[:2]
        ]
        assert [t[:8] for t in left[:2]] == [t[:8] for t in right[:2]][::-1]
        assert before[1] == order[1]
        assert (before[1] == swapped[1]) == same


def test_paired_metric_and_agreement_control():
    y = np.array([[1, 0, 0, 1], [1, 0, 1, 0]])
    same = np.array([False, True])
    actual = score([[0.9, 0.1, 0.9, 0.1], [0.9, 0.1, 0.9, 0.1]], y, same)
    assert actual["pair"].tolist() == [0.0]
    assert actual["ordinary"].tolist() == [1.0, 1.0]
    assert actual["agreement"].tolist() == [1.0]
    assert actual["source_sensitivity"].tolist() == [0.0]
    assert policy_gain(
        {"source": 0.70, "ordinary": 0.65, "order": 0.75}
    ) == pytest.approx(-0.05)


def test_birth_year_filter_handles_out_of_range_birth_and_unrelated_numbers():
    from mask_conflict.source_policy_data import eligible_birth_year

    assert (
        eligible_birth_year("X (born Brescia, 1770 - died Milan, 1819) was a writer.")
        is None
    )
    assert (
        eligible_birth_year("X (born 31 January 1985) competes in the 3000 metres.")
        == "1985"
    )
