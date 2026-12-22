"""A one-presentation letter decision at the exact document order used for generation."""

import csv
import collections
import numpy as np
from .common import ROOT, REPORT, OUT, PANELS, read, save, order
from .analysis import interval


# 补充检验沿用两套双日期题。把二选一的资料顺序和自由短答对齐，减少展示顺序对两者比较的影响。
def main():
    # 读取 Dream 不给选项时的短答。exact 要求规范化后的整段回答匹配正确别名，同时列出新旧两个值会失分。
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
                # 固定同一种选项顺序判断两日期能否都答对，然后平均两种顺序的得分。这与先平均四种布局概率再判分的口径不同。
                letter = np.mean([rs[i][0, o] and rs[i][1, o] for o in (0, 1)])
                # 每个日期只生成一次短答。两个日期都正确才算该组成功。
                generated = float(all(raw[panel, i, s, d] for d in pmap[i]["dates"]))
                vals.append([letter, generated])
            scores[s] = np.array(vals)
        # 按主体配对比较基础版与开发集选中的微调版。正差值代表基础版领先，两种答题方式分别计分。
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
