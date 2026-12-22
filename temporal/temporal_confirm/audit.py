"""Independently check release, exclusions, renderings, archival replay and cross-panel lexical overlap."""

import json
from pathlib import Path
import numpy as np
from .common import OUT, ROOT, REPORT, PILOT, STATES, norm, read, save, sha
from .analysis import measure


def main():
    A, B = (read(OUT / p / "pairs.json") for p in ("situated", "templama"))
    # 这里比较 29 组 SituatedQA 和 48 组 TempLAMA。即便两组主体互不重复，主体也可能恰好是另一题的答案。
    # 这里单独排除这些关联题做稳健性检验，主要结果仍使用完整测试集。
    cross = [
        (a["id"], b["id"])
        for a in A
        for b in B
        if norm(a["entity"]) in {norm(y) for y in b["answers"]}
        or norm(b["entity"]) in {norm(y) for y in a["answers"]}
    ]
    assert not {norm(a["entity"]) for a in A}.intersection(norm(b["entity"]) for b in B)
    old = read(PILOT / "data/pairs.json")
    assert not {str(r["id"]) for r in old}.intersection(str(x["id"]) for x in A)
    details = {
        "cross_subjects": 0,
        "cross_subject_as_answer_pairs": cross,
        "panels": {},
    }
    old_inputs = {r["input_sha256"] for r in read(PILOT / "scores/base.json")["rows"]}
    confirmation_inputs = set()
    for label, ps, drop in [
        ("situated", A, {a for a, _ in cross}),
        ("templama", B, {b for _, b in cross}),
    ]:
        panel = OUT / label
        scores = {}
        hashes = set()
        ids = [str(p["id"]) for p in ps if p["id"] not in drop]
        for s in STATES:
            d = read(panel / "scores" / f"{s}.json")
            # 每个日期给单条记录时有两种选项顺序，给双条记录时再交叉两种记录顺序，因此每组共 2×(2+4) 次输入。
            # 主指标先按正确答案对齐并平均同一日期下的候选概率，两个日期都超过 0.500001 才算配对成功。
            metrics = measure(d["rows"], d["signature"]["letters"])
            assert len(d["rows"]) == len(ps) * 12 and len(metrics) == len(ps)
            assert d["signature"]["weights"]["state"] == s and d["signature"][
                "pairs_sha256"
            ] == sha(panel / "pairs.json")
            assert d["diagnostics"]["sentinel_count"] == 4
            anchor = d["diagnostics"]["sentinel_max_abs_error"]
            assert anchor["ce"] < 0.0005 and anchor["candidate_ce"] < 0.0001
            row_ids = tuple(r["input_sha256"] for r in d["rows"])
            hashes.add(hash(row_ids))
            scores[s] = {
                k: float(np.mean([metrics[i][k] for i in ids]))
                for k in [
                    "both_valid",
                    "both_pair",
                    "single_pair",
                    "both_native_correct",
                    "both_matched_single_presentation_pair",
                ]
            }
        assert len(hashes) == 1
        art = read(panel / "scores/base.json")
        new_inputs = {r["input_sha256"] for r in art["rows"]}
        assert not old_inputs.intersection(
            new_inputs
        ) and not confirmation_inputs.intersection(new_inputs)
        confirmation_inputs.update(new_inputs)

        # 下方变化量为三个微调终点的均值减去基础版。格式合规只看首词元是否为 A 或 B，双日期得分还要求内容正确。
        def delta(k):
            return float(
                np.mean([scores[s][k] for s in STATES[1:]]) - scores["base"][k]
            )

        details["panels"][label] = {
            "sensitivity_n": len(ids),
            "drop_ids": sorted(drop),
            "format_change": delta("both_valid"),
            "mixed_pair_change": delta("both_pair"),
            "mixed_minus_single_change": delta("both_pair") - delta("single_pair"),
            "native_correct_change": delta("both_native_correct"),
            "all_four_input_manifests_equal": True,
            "n_distinct_new_prompts": len(new_inputs),
            "shared_prompt_hashes_with_dev_or_other_panel": 0,
            "all_archived_parity_checks_pass": True,
        }
    save(OUT / "integrity.json", details)
    print(details)


if __name__ == "__main__":
    main()
