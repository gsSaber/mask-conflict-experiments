import copy

import pytest
import torch

from mask_conflict.data import MASK, Population, View, combine
from mask_conflict.experiment import evaluate, gradient, loss, probe
from mask_conflict.followup import restricted_posterior
from mask_conflict.layout_control import fixed_layout_views
from mask_conflict.model import TinyDenoiser, branch_model, branch_with_roles


@pytest.fixture(autouse=True)
def setup():
    torch.set_num_threads(2)
    torch.manual_seed(7)


def test_paired_masks_and_targets():
    p = Population()
    assert p.raw_a.shape == (512, 9)
    assert torch.all((p.raw_a == MASK).sum(-1) == 2)
    assert torch.all((p.raw_b == MASK).sum(-1) == 2)
    assert torch.all(p.raw_a[:, -1] == MASK)
    assert torch.all(p.raw_b[:, -1] == MASK)
    assert torch.all(p.raw_a[:, 2] == p.raw_b[:, 2])
    assert torch.all((p.raw_a != p.raw_b).sum(-1) == 2)
    assert float(p.raw_weights.sum()) == pytest.approx(1.0)
    for view in p.views.values():
        assert len(view.x) == 32
        assert torch.allclose(view.posterior.sum(-1), torch.ones(32))


def test_exact_marginalization_preserves_hard_label_loss_and_gradient():
    p, model = Population(), TinyDenoiser()
    for name, raw in (("A", p.raw_a), ("B", p.raw_b)):
        full = View(
            raw, torch.nn.functional.one_hot(p.labels, 4).float(), p.raw_weights.float()
        )
        assert float(loss(model, full).detach()) == pytest.approx(
            float(loss(model, p.views[name]).detach()), abs=2e-6
        )
        assert torch.allclose(
            gradient(model, full), gradient(model, p.views[name]), atol=2e-6, rtol=2e-4
        )


def test_no_information_null_and_bayes_floor():
    p = Population(0.25)
    assert p.views["A"].entropy == pytest.approx(p.views["B"].entropy, abs=1e-7)
    assert Population().views["A"].entropy < Population().views["B"].entropy
    for view in p.views.values():
        for x, posterior in zip(view.x, view.posterior):
            s = int(x[2]) - 6
            assert float(posterior[s]) == pytest.approx(0.75)


def test_fixed_layout_preserves_bayes_risk_and_compute_shape():
    population = Population()
    for regime, view in fixed_layout_views(population).items():
        assert len(view.x) == 32
        assert torch.all(view.x[:, 3] == 3)
        assert float(view.weight.sum()) == pytest.approx(1.0)
        assert view.entropy == pytest.approx(population.views[regime].entropy, abs=1e-7)


def test_role_blind_oracle_matches_exact_marginal_distribution():
    population = Population()
    aggregated = {}
    for view in population.views.values():
        for x, posterior, weight in zip(view.x, view.posterior, view.weight):
            visible = int(x[4]) if int(x[4]) >= 6 else int(x[6])
            key = (int(x[2]), visible)
            aggregated.setdefault(key, torch.zeros(4, dtype=torch.float64))
            aggregated[key] += 0.5 * weight.double() * posterior.double()
    view = population.views["A"]
    for x, prediction in zip(view.x, restricted_posterior(view.x)):
        visible = int(x[4]) if int(x[4]) >= 6 else int(x[6])
        target = aggregated[(int(x[2]), visible)]
        assert torch.allclose(prediction, target / target.sum(), atol=1e-7, rtol=1e-7)


def test_interventions_start_from_identical_function_and_match_capacity():
    base = TinyDenoiser()
    x = combine(*Population().views.values()).x
    routed, sham = branch_model(base, "visibility"), branch_model(base, "sham")
    assert torch.equal(base(x), routed(x))
    assert torch.equal(base(x), sham(x))
    assert sum(p.numel() for p in routed.parameters()) == sum(
        p.numel() for p in sham.parameters()
    )


def test_probe_restores_parameters_and_matches_norm_and_derivative():
    model = TinyDenoiser()
    state = copy.deepcopy(model.state_dict())
    result = probe(model, Population().views, epsilons=(0.001,))
    for name, value in model.state_dict().items():
        assert torch.equal(value, state[name])
    for update in result["updates"]:
        assert update["descent"]["update_norm"] == pytest.approx(0.001, rel=2e-4)
        for target in ("A", "B"):
            assert update["symmetric_delta_" + target] == pytest.approx(
                update["predicted_delta_" + target], rel=0.02, abs=2e-7
            )
        if update["source"] in ("A", "B"):
            assert update["descent"]["delta_" + update["source"]] < 0


def test_role_tag_intervention_and_control_preserve_initial_function():
    base = TinyDenoiser()
    x = combine(*Population().views.values()).x
    semantic, position = (
        branch_with_roles(base, "semantic"),
        branch_with_roles(base, "position"),
    )
    assert torch.equal(base(x), semantic(x))
    assert torch.equal(base(x), position(x))
    assert sum(p.numel() for p in semantic.parameters()) == sum(
        p.numel() for p in position.parameters()
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
def test_mps_cpu_loss_and_gradient_agree():
    p, cpu = Population(), TinyDenoiser()
    mps = copy.deepcopy(cpu).to("mps")
    full = combine(*p.views.values())
    assert float(loss(cpu, full).detach()) == pytest.approx(
        float(loss(mps, full.to("mps")).detach()), abs=1e-5
    )
    assert torch.allclose(
        gradient(cpu, full), gradient(mps, full.to("mps")).cpu(), atol=2e-5, rtol=2e-3
    )
    cpu_metrics = evaluate(cpu, p.views)
    mps_metrics = evaluate(mps, {k: v.to("mps") for k, v in p.views.items()})
    assert mps_metrics["mean_excess"] == pytest.approx(
        cpu_metrics["mean_excess"], abs=1e-5
    )
