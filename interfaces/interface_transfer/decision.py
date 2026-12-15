"""Rebuild the generation-aware development choice and its decisions with saved responses."""

from .common import ROOT, OUT, read, save
from .analysis import assess
import numpy as np


def check_development():
    pmap = {
        str(p["id"]): p for p in read(ROOT / "results/temporal-pilot/data/pairs.json")
    }
    expected = read(OUT / "open-dev-selection.json")
    scores = {}
    for s in ("base", "11"):
        rows = [
            r
            for f in sorted((OUT / "open-dev" / s / "batches").glob("*.json"))
            for r in read(f)
        ]
        assert len(rows) == 2 * len(pmap)
        values = {}
        for r in rows:
            i = str(r["id"])
            t = r["target"]
            assert (i, t) not in values
            values[i, t] = assess(r["response"], pmap[i]["aliases"], t)[0]
        scores[s] = float(np.mean([values[i, 0] and values[i, 1] for i in pmap]))
    assert expected["scores"] == scores and expected["selected"] == max(
        ("base", "11"), key=scores.get
    )


def test_decision():
    selection = read(OUT / "open-dev-selection.json")
    g = read(OUT / "generation-analysis.json")
    chosen = selection["selected"]
    other = "11" if chosen == "base" else "base"
    panels = {}
    for panel, d in g["panels"].items():

        def contrast(key):
            v = d["base_minus_11"][key]
            if chosen == "base":
                return v
            return dict(mean=-v["mean"], ci95=[-v["ci95"][1], -v["ci95"][0]])

        em = contrast("both_exact_pair")
        sp = contrast("both_span_pair")
        panels[panel] = dict(
            better_than=other,
            exact_gain=em,
            span_gain=sp,
            above_floor=d["gates"]["floor"],
            decision_gain=em["mean"] >= 0.05
            and em["ci95"][0] > 0
            and sp["mean"] > 0
            and d["gates"]["floor"],
        )
    save(
        OUT / "open-decision.json",
        dict(chosen=chosen, development_scores=selection["scores"], panels=panels),
    )
    print("Open decision", chosen, panels)


if __name__ == "__main__":
    check_development()
    test_decision()
