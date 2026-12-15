"""Compare two equally expensive ways to counterbalance a two-record, two-option readout."""

import argparse
import collections
import numpy as np
from .common import OUT, PILOT, REPORT, STATES, read, save, sha

EPS = 1e-6


def policy_rows(artifact):
    cells = collections.defaultdict(dict)
    for r in artifact["rows"]:
        if r["condition"] != "both":
            continue
        # The class-0 answer identity stays fixed across dates and is NOT the gold on the new date.
        prob_old = r["p_A"] if r["option_order"][0] == 0 else 1 - r["p_A"]
        cells[str(r["pair_id"])][
            r["target_date_index"], r["option_order"][0], r["doc_order"][0]
        ] = prob_old
    result = {}
    for q, block in cells.items():
        assert len(block) == 8
        p = np.array(
            [[[block[i, j, k] for k in range(2)] for j in range(2)] for i in range(2)]
        )

        def score(prob):
            return float(np.mean((prob[0] > 0.5 + EPS) & (prob[1] < 0.5 - EPS)))

        result[q] = {
            "one": score(p),
            "swap_options": score(p.mean(1)),
            "swap_documents": score(p.mean(2)),
            "four": score(p.mean((1, 2))),
        }
    return result


def calc(folder):
    bystate = {s: policy_rows(read(folder / "scores" / f"{s}.json")) for s in STATES}
    keys = sorted(bystate["base"])
    assert all(sorted(state) == keys for state in bystate.values())
    return {
        s: {k: np.array([v[i][k] for i in keys]) for k in v[keys[0]]}
        for s, v in bystate.items()
    }


def do(panel):
    choices = ("swap_documents", "swap_options")
    if panel == "selectors":
        scores = calc(PILOT)
        dev = {k: float(np.mean([scores[s][k] for s in STATES[1:]])) for k in choices}
        selected = max(choices, key=dev.get)
        save(
            OUT / "two-call-selection.json",
            dict(
                dev_scores=dev,
                action=selected,
                protocol_sha256=sha(REPORT / "ORDER_BUDGET.md"),
            ),
        )
        print(dev, selected)
        return
    folder = OUT / panel
    v = calc(folder)
    rule = read(OUT / "two-call-selection.json")
    assert rule["protocol_sha256"] == sha(REPORT / "ORDER_BUDGET.md")
    use = rule["action"]
    other = next(s for s in choices if s != use)
    avg = {k: np.mean([v[s][k] for s in STATES[1:]], axis=0) for k in v["base"]}
    diff = avg[use] - avg[other]
    one = avg[use] - avg["one"]
    n = len(diff)
    idx = np.random.default_rng(20261128).integers(n, size=(10000, n))
    ci = np.quantile(diff[idx].mean(1), [0.025, 0.975]).tolist()
    # Cross-check the one/four-call endpoints against the original frozen analysis.
    main = read(folder / "analysis.json")
    for s in STATES:
        assert (
            abs(
                v[s]["one"].mean()
                - main["states"][s]["both_matched_single_presentation_pair"]
            )
            < 1e-10
        )
        assert abs(v[s]["four"].mean() - main["states"][s]["both_pair"]) < 1e-10
    save(
        folder / "order-budget.json",
        dict(
            rule=use,
            states={
                s: {k: float(x.mean()) for k, x in row.items()} for s, row in v.items()
            },
            endpoint_mean={k: float(x.mean()) for k, x in avg.items()},
            equal_cost_gain=float(diff.mean()),
            ci95=ci,
            over_one_call=float(one.mean()),
            passed=bool(diff.mean() >= 0.05 and ci[0] > 0 and one.mean() > 0),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=["selectors", "situated", "templama"])
    do(p.parse_args().panel)
