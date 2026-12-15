"""Compute the source-blind minimax excess in nats. Only the Python standard library is used."""

import itertools
import json
import math
from decimal import Decimal, localcontext


def match_probability(prior_accuracy, channel_accuracy, classes):
    return (
        prior_accuracy * channel_accuracy
        + (1 - prior_accuracy) * (1 - channel_accuracy) / (classes - 1)
    )


def binary_kl(p, q):
    return p * (p / q).ln() + (1 - p) * ((1 - p) / (1 - q)).ln()


def channel_excess(truth, prediction, prior, classes):
    """Posterior KL from the chain rule on the joint and observed marginals."""
    marginal_truth = match_probability(prior, truth, classes)
    marginal_prediction = match_probability(prior, prediction, classes)
    return binary_kl(truth, prediction) - binary_kl(marginal_truth, marginal_prediction)


def enumerated_excess(truth, prediction, prior, classes):
    """Independent float64 check over the target, weak clue and visible value."""
    def joint(y, s, v, accuracy):
        p_s = prior if y == s else (1 - prior) / (classes - 1)
        p_v = accuracy if y == v else (1 - accuracy) / (classes - 1)
        return p_s * p_v / classes

    contributions = []
    for s, v in itertools.product(range(classes), repeat=2):
        actual = [joint(y, s, v, truth) for y in range(classes)]
        fitted = [joint(y, s, v, prediction) for y in range(classes)]
        p_x, q_x = math.fsum(actual), math.fsum(fitted)
        for p, q in zip(actual, fitted):
            contributions.append(p * math.log((p / p_x) / (q / q_x)))
    return math.fsum(contributions)


def compute():
    with localcontext() as ctx:
        ctx.prec = 60
        classes = 4
        a, r_a, r_b = map(Decimal, ("0.75", "0.95", "0.25"))
        lo, hi = r_b, r_a
        while hi - lo > Decimal("1e-35"):
            r = (lo + hi) / 2
            if channel_excess(r_a, r, a, classes) > channel_excess(r_b, r, a, classes):
                lo = r
            else:
                hi = r
        r = (lo + hi) / 2
        w = (r - r_b) / (r_a - r_b)
        risks = [channel_excess(t, r, a, classes) for t in (r_a, r_b)]
        lower = w * risks[0] + (1 - w) * risks[1]
        upper = max(risks)
        assert 0 <= upper - lower < Decimal("1e-33")
        numerical_errors = []
        for trial_r in (r_b, Decimal(".425"), Decimal(".60"), r, Decimal(".775"), r_a):
            for t in (r_a, r_b):
                exact_form = channel_excess(t, trial_r, a, classes)
                enumerated = enumerated_excess(float(t), float(trial_r), float(a), classes)
                numerical_errors.append(abs(float(exact_form) - enumerated))
        assert max(numerical_errors) < 1e-13
        return {
            "classes": classes,
            "weak_clue_accuracy": float(a),
            "view_reliabilities": [float(r_a), float(r_b)],
            "equalizer_reliability": float(r),
            "least_favourable_A_weight": float(w),
            "equalizer_excess_A_B_nats": [float(x) for x in risks],
            "weighted_lower_bound_nats": float(lower),
            "attainable_upper_bound_nats": float(upper),
            "numerical_primal_dual_gap_nats": float(upper - lower),
            "maximum_error_against_direct_enumeration_nats": max(numerical_errors),
        }


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2))
