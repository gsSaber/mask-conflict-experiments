"""A one-presentation letter decision at the exact document order used for generation."""

import csv
import collections
import numpy as np
from .common import ROOT, REPORT, OUT, PANELS, read, save, order
from .analysis import interval


def main():
    with (REPORT / "generated-answers.csv").open() as f:
        raw = {
            (r["panel"], r["id"], r["state"], r["date"]): r["exact"] == "True"
            for r in csv.DictReader(f)
            if r["condition"] == "both"
        }
    result = {}
    for panel in PANELS:
        pmap = {
            str(r["id"]): r
            for r in read(ROOT / "results/temporal-confirm" / panel / "pairs.json")
        }
        scores = {}
        for s in ("base", "11"):
            ds = read(
                ROOT / "results/temporal-confirm" / panel / "scores" / f"{s}.json"
            )["rows"]
            rs = collections.defaultdict(dict)
            for r in ds:
                q = str(r["pair_id"])
                if r["condition"] == "both" and tuple(r["doc_order"]) == order(
                    panel, q
                ):
                    k = (r["target_date_index"], r["option_order"][0])
                    assert k not in rs[q]
                    rs[q][k] = r["p_correct"] > 0.500001
            vals = []
            for i in sorted(pmap):
                assert len(rs[i]) == 4
                letter = np.mean([rs[i][0, o] and rs[i][1, o] for o in (0, 1)])
                generated = float(all(raw[panel, i, s, d] for d in pmap[i]["dates"]))
                vals.append([letter, generated])
            scores[s] = np.array(vals)
        delta = scores["base"] - scores["11"]
        n = len(delta)
        idx = np.random.default_rng(20261128).integers(n, size=(10000, n))
        result[panel] = dict(
            matched_letter_advantage=interval(delta[:, 0], idx),
            generation_advantage=interval(delta[:, 1], idx),
            generation_minus_matched_letter_advantage=interval(
                delta[:, 1] - delta[:, 0], idx
            ),
            state_means={s: v.mean(axis=0).tolist() for s, v in scores.items()},
        )
    save(OUT / "matched-layout.json", result)


if __name__ == "__main__":
    main()
