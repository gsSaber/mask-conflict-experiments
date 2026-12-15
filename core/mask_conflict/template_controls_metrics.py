"""Paired four-candidate diagnostics for source-role inference and report extraction."""

import numpy as np
import torch


def _checked_log_probs(log_probs, n, views):
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.shape != (n, views, 4):
        raise ValueError(
            f"Expected {n} rows of {views} four-candidate distributions, got {lp.shape}"
        )
    if not np.isfinite(lp).all() or not np.allclose(np.logaddexp.reduce(lp, axis=-1), 0, atol=2e-5):
        raise ValueError("Expected finite, candidate-normalized log probabilities")
    return lp


def _relative_entropy(q, lp):
    # All oracle probabilities are positive for the controlled channels.
    return (q * (np.log(q) - lp)).sum(axis=-1)


def inference_metrics(rows, log_probs, pooled_reliability=0.60):
    """Use row × (A, B, query-swapped A) × candidate probabilities, in log space.

    B hides E and shows D. The query-swapped A keeps E's value/position visible
    but changes its assigned role. Its carried-over hard label is never scored.
    """
    n = len(rows)
    lp = _checked_log_probs(log_probs, n, 3)
    if not 0 < pooled_reliability < 1:
        raise ValueError("Pooled reliability must be in (0, 1)")
    q = np.asarray([row["q"] for row in rows], dtype=np.float64)
    if q.shape != lp.shape or not (q > 0).all() or not np.allclose(q.sum(-1), 1):
        raise ValueError("Invalid four-choice oracle posteriors")
    visible = []
    for row in rows:
        a, b = row["x"][:2]
        mask = a[row["index"]]
        changed = [(u, v) for u, v in zip(a, b, strict=True) if u != v]
        if len(changed) != 2 or any((u == mask) == (v == mask) for u, v in changed):
            raise ValueError(f"Invalid two-view mask intervention in {row['id']}")
        (e,) = [u for u, v in changed if v == mask]
        (d,) = [v for u, v in changed if u == mask]
        visible.append([row["c"].index(e), row["c"].index(d)])
    visible = np.asarray(visible)
    weak = q[:, 1].argmax(axis=-1)
    evidence = visible[:, 0]
    discordant = weak != evidence
    likelihood = np.where(
        visible[:, :, None] == np.arange(4), pooled_reliability, (1 - pooled_reliability) / 3
    )
    blind = q[:, 1:2] * likelihood
    blind /= blind.sum(axis=-1, keepdims=True)
    ix = np.arange(n)
    y = np.array([row["y"] for row in rows])
    counterfactual_difference = lp[:, 0] - lp[:, 2]
    role_logodds = counterfactual_difference[ix, evidence] - counterfactual_difference[ix, weak]
    result = {key: [row[key] for row in rows] for key in ("id", "domain", "template")}
    result["discordant"] = discordant.tolist()
    result["role_logodds"] = [
        float(x) if keeps else None for x, keeps in zip(role_logodds, discordant)
    ]
    probabilities = np.exp(lp)
    for view, label in enumerate(("a", "b", "cf")):
        result[f"probs_{label}"] = probabilities[:, view].tolist()
    result["role_tv"] = (
        0.5 * np.abs(probabilities[:, 0] - probabilities[:, 2]).sum(axis=-1)
    ).tolist()
    for view, label in enumerate(("a", "b")):
        result[f"kl_{label}"] = _relative_entropy(q[:, view], lp[:, view]).tolist()
        result[f"blind_kl_{label}"] = _relative_entropy(blind[:, view], lp[:, view]).tolist()
        result[f"nll_{label}"] = (-lp[ix, view, y]).tolist()
        result[f"accuracy_{label}"] = (lp[:, view].argmax(axis=-1) == y).tolist()
    return result


@torch.no_grad()
def evaluate_inference(cache, adapter=None):
    """Score a Cache in batches, then perform reductions and differences in float64."""
    views = [
        torch.cat(
            [cache.forward(v, ids, adapter).log_softmax(-1).cpu() for ids in cache.slices()]
        ).numpy()
        for v in range(3)
    ]
    return inference_metrics(cache.rows, np.stack(views, axis=1))


def extraction_metrics(log_probs, targets):
    """Score paired distinct-report queries. Positive log-odds contrast favors correct binding."""
    targets = np.asarray(targets)
    lp = _checked_log_probs(log_probs, len(targets), 2)
    if targets.shape != lp.shape[:2] or not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("Expected two integer class indices per record")
    if (targets[:, 0] == targets[:, 1]).any() or ((targets < 0) | (targets >= 4)).any():
        raise ValueError("Each extraction pair must query two distinct four-choice values")
    ix = np.arange(len(targets))
    first, second = targets.T
    correct = lp.argmax(axis=-1) == targets
    contrast = lp[:, 0] - lp[:, 1]
    return {
        "both_correct": correct.all(axis=-1).tolist(),
        "accuracy": correct.mean(axis=-1).tolist(),
        "query_logodds": (contrast[ix, first] - contrast[ix, second]).tolist(),
    }
