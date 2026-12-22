"""Distinguish directional failure from a persistent answer preference in a fixed layout."""

import collections, math
import numpy as np
from .common import ROOT, OUT, PANELS, STATES, read, save, sha, REPORT
from .analysis import interval

TAU = math.log((0.5 + 1e-6) / (0.5 - 1e-6))


# 固定排列下的探索性分析。z0、z1 分别表示在旧日期和新日期下，旧答案相对新答案的对数几率。
# g 衡量日期变化让模型转向新答案的幅度，b 衡量对某个答案的固定偏好。即使方向正确，也可能不足以改变首选答案。
def split(z0, z1):
    g = (z0 - z1) / 2
    b = (z0 + z1) / 2
    success = z0 > TAU and z1 < -TAU
    assert success == (g > abs(b) + TAU) or abs(g - abs(b) - TAU) < 1e-9
    return int(success), int(not success and g <= 0), int(not success and g > 0)


def layout_scores(rows, offset):
    cells = collections.defaultdict(dict)
    for row in rows:
        if row["condition"] != "both":
            continue
        key = (tuple(row["option_order"]), tuple(row["doc_order"]))
        L = row["logits"][0] - row["logits"][1]
        # 选项会互换位置。先将差值统一为旧答案减新答案，避免把 A 或 B 的位置偏好误读成日期偏好。
        sign = 1 if key[0][0] == 0 else -1
        cells[str(row["pair_id"])].setdefault(key, {})[row["target_date_index"]] = (
            sign * L,
            sign * (L - offset),
        )
    result = {}
    for q, by_layout in cells.items():
        assert len(by_layout) == 4
        values = []
        for dates in by_layout.values():
            x, a = dates[0]
            y, b = dates[1]
            wins, reverse, insufficient = split(x, y)
            values.append((wins, reverse, insufficient, split(a, b)[0]))
        result[q] = np.mean(values, axis=0)
    return result


def main():
    summary = {}
    for name in ["dream", "qwen"]:
        output = {}
        for panel in PANELS:
            by_state = {}
            for s in STATES:
                offset = 0.0
                if name == "dream":
                    # 仅用开发题估计固定的字母偏好，在两套测试题上重复使用该偏移量。测试题的正确答案不参与拟合。
                    dev = read(ROOT / "results/temporal-pilot/scores" / f"{s}.json")[
                        "rows"
                    ]
                    offset = float(
                        np.mean(
                            [
                                r["logits"][0] - r["logits"][1]
                                for r in dev
                                if r["condition"] == "both"
                            ]
                        )
                    )
                    rows = read(
                        ROOT
                        / "results/temporal-confirm"
                        / panel
                        / "scores"
                        / f"{s}.json"
                    )["rows"]
                else:
                    rows = [
                        r
                        for r in read(OUT / "qwen" / f"{s}.json")["rows"]
                        if r["panel"] == panel
                    ]
                by_state[s] = layout_scores(rows, offset)
            keys = sorted(by_state["base"])
            n = len(keys)
            arrays = np.array([[by_state[s][q] for q in keys] for s in STATES])
            assert np.allclose(arrays[:, :, :3].sum(axis=2), 1)
            base = arrays[0]
            endpoints = arrays[1:].mean(axis=0)
            idx = np.random.default_rng(20261128).integers(n, size=(10000, n))
            d = endpoints - base
            records = {
                k: {
                    "base": float(base[:, j].mean()),
                    "endpoint_mean": float(endpoints[:, j].mean()),
                    "change": interval(d[:, j], idx),
                }
                for j, k in enumerate(
                    (
                        "pair_success",
                        "nonpositive_date_direction",
                        "positive_but_insufficient",
                    )
                )
            }
            if name == "dream":
                records["global_centering_gain"] = interval(
                    endpoints[:, 3] - endpoints[:, 0], idx
                )
            output[panel] = records
        summary[name] = output
    save(OUT / "layout-diagnostic.json", summary)
    for model, data in summary.items():
        for panel, r in data.items():
            print(
                model,
                panel,
                {
                    k: round(v["change"]["mean"] if "change" in v else v["mean"], 3)
                    for k, v in r.items()
                },
            )


if __name__ == "__main__":
    main()
