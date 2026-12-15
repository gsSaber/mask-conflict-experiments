"""Recompute minimax checks on recorded probabilities, without requiring the training machine."""

import json
from pathlib import Path
import sys
from statistics import mean
import numpy as np

from minimax import compute

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "equalizer_code"))
from mask_conflict.data import Population
from mask_conflict.mixture_prediction import exact_inputs


def main():
    out = ROOT / "equalizer_results"
    summary = json.loads((out / "summary.json").read_text())
    theory = compute()
    assert theory == summary["theory"]
    contexts = exact_inputs(Population(0.95), theory["least_favourable_A_weight"], 0.95)
    for branch, expected in summary["branches"].items():
        rows = []
        for seed in (11, 22, 33, 44, 55):
            views = json.loads((out / f"seed-{seed}-{branch}.json").read_text())[
                "views"
            ]
            risks = []
            for v, (_, q, _, w) in contexts.items():
                target = q.numpy()
                pred = np.asarray(views[v]["probabilities"])
                assert np.allclose(pred.sum(axis=1), 1)
                risk = float(
                    np.sum(
                        w.numpy()[:, None] * target * (np.log(target) - np.log(pred))
                    )
                )
                assert abs(risk - views[v]["excess"]) < 1e-7
                risks.append(risk)
            rows.append(risks)
        assert abs(mean(max(p) for p in rows) - expected["worst_mean"]) < 1e-7
        assert sum(max(p) < 0.1 for p in rows) == expected["both_below_0.10"]
    print("Verified all 15 fits directly from their conditional probabilities.")


if __name__ == "__main__":
    main()
