import pytest
import torch

from mask_conflict.data import EVIDENCE, MASK, NUISANCE, Population
from mask_conflict.experiment import train
from mask_conflict.followup import restricted_posterior
from mask_conflict.marker_ablation import make_model, marker_view
from mask_conflict.model import TinyDenoiser


@pytest.mark.parametrize("markers", ["removed", "shared"])
def test_anonymous_inputs_have_the_pooled_posterior(markers):
    pop = Population()
    a, b = [marker_view(pop.views[v], markers) for v in "AB"]
    for v, view in zip("AB", (a, b)):
        original = pop.views[v]
        assert torch.equal(view.weight, original.weight)
        assert torch.equal(view.posterior, original.posterior)
        assert torch.all((view.x == MASK).sum(1) == 2)
        if markers == "removed":
            assert torch.equal(view.x, original.x[:, [0, 1, 2, 4, 6, 7, 8]])
            assert not ((view.x == EVIDENCE) | (view.x == NUISANCE)).any()
        else:
            shared = original.x.masked_fill(original.x == NUISANCE, EVIDENCE)
            assert torch.equal(view.x, shared)

    # Each exact token sequence occurs in both views, with different masses.
    by_input = {tuple(row): i for i, row in enumerate(b.x.tolist())}
    order = [by_input[tuple(row)] for row in a.x.tolist()]
    assert len(set(order)) == len(by_input) == 32
    wa, wb = a.weight[:, None].double(), b.weight[order, None].double()
    pooled = (wa * a.posterior + wb * b.posterior[order]) / (wa + wb)
    torch.testing.assert_close(
        pooled, restricted_posterior(pop.views["A"].x, 0.60), atol=1e-7, rtol=0
    )


@pytest.mark.parametrize("position", ["abs002", "rope"])
def test_removed_markers_use_seven_positions_and_matched_weights(position):
    pop = Population()
    views = {v: marker_view(view, "removed") for v, view in pop.views.items()}
    initial = TinyDenoiser()
    model = make_model(initial, position, 7)
    for name, param in model.named_parameters():
        expected = initial.get_parameter(name)
        assert torch.equal(param, expected[:7] if name == "position" else expected)
        assert param.data_ptr() != expected.data_ptr()
    fit = train(model, pop, views, 1, 0.002, "cpu", cosine=True)
    assert fit["tokens_per_sequence"] == 7
    assert fit["sequences_per_step"] == 64
