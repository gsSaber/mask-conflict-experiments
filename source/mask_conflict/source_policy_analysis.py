"""Paired, document-level analysis for the locked source policy study."""

import argparse
import json

import numpy as np

from .mixture_prediction import atomic_save
from .source_policy import POLICIES, SEEDS, STATES, fingerprint
from .source_policy_data import OUT, examples

MODELS = ("mdlm", "diffugpt", "qwen")


# 用人物出生年份测试模型能否跟着署名选择资料。预热、训练、诊断、测试四组不共用页面、人物或句子。
# 诊断集检查分支训练前能否读懂单条资料，测试集比较普通训练、调换记录顺序、互换署名并修正答案三种做法。
def score(probs, labels, agree):
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels)
    assert (
        p.shape == y.shape
        and np.isfinite(p).all()
        and np.logical_and(0 <= p, p <= 1).all()
    )
    correct = (p > 0.5) == y
    conflict = ~agree
    # 每对资料有两种年份说法。前两列按原署名提问，第 3、4 列保留说法、互换署名。诊断集的第 5、6 列是单条阅读题。
    # 同一说法在两种署名下都答对才得分，再对两种说法取平均。主结果只用 256 对中年份不同的 192 对。
    okay = np.logical_and(correct[:, :2], correct[:, 2:4]).mean(axis=1)
    # 按照原说法的真假统一差值的方向。正值表示说法从假变真时，模型更倾向回答 yes。
    signed = ((2 * y[:, :2] - 1) * (p[:, :2] - p[:, 2:4])).mean(axis=1)
    pt = np.where(y == 1, p, 1 - p)
    return {
        "pair": okay[conflict],
        "source_sensitivity": signed[conflict],
        "ordinary": correct[:, :2].mean(axis=1),
        "agreement": correct[agree, :4].mean(axis=1),
        "ce": -np.log(np.clip(pt[:, :4], 1e-15, 1)).mean(axis=1),
        **({"single": correct[:, 4:6].mean(axis=1)} if p.shape[1] == 6 else {}),
    }


def policy_gain(scores):
    # 增益以两个对照中配对准确率更高的那个为基准。交换顺序不会改变答案，交换署名则可能改变答案。
    return scores["source"] - np.maximum(scores["ordinary"], scores["order"])


def bounds(draws):
    return np.quantile(draws, (0.025, 0.975)).tolist()


def evaluate(kind, data, sign):
    inputs = {}
    for s in ("diagnostic", "test"):
        inputs[s] = (
            [tuple(y for _, y in examples(row, s)) for row in data[s]],
            np.array([r["agree"] for r in data[s]], dtype=bool),
        )
    return evaluate_labels(kind, inputs, sign)


def evaluate_labels(kind, inputs, sign):
    directory = OUT / kind
    done = json.loads((directory / "completed.json").read_text())
    assert done["fingerprint"] == sign
    counts = sum(~inputs["test"][1])
    rng = np.random.default_rng(822711)
    # 按资料对整体重采样，保留同一题在各训练方法下的关联，避免把多次提问当作彼此独立的题。
    indices = rng.integers(counts, size=(10000, counts))
    ordinary_indices = rng.integers(len(inputs["test"][0]), size=(10000, len(inputs["test"][0])))
    states, draws, per_seed = {}, {}, {}
    for state in STATES:
        seed_outputs = []
        for seed in SEEDS:
            rec = json.loads(
                (directory / f"seed-{seed}-state-{state}.json").read_text()
            )
            assert (
                rec["fingerprint"] == sign
                and len({r["input_tokens"] for r in rec["policies"].values()}) == 1
            )
            d = score(rec["diagnostic"], *inputs["diagnostic"])
            effects = {"initial": score(rec["initial_test"], *inputs["test"])}
            effects.update(
                {
                    k: score(r["test"], *inputs["test"])
                    for k, r in rec["policies"].items()
                }
            )
            seed_outputs.append((d, effects))
            per_seed[f"{state}/{seed}"] = {
                "S": float(d["source_sensitivity"].mean()),
                "single": float(d["single"].mean()),
                "tokens_each_arm": rec["policies"]["ordinary"]["input_tokens"],
                "test": {
                    k: {m: float(v.mean()) for m, v in r.items()}
                    for k, r in effects.items()
                },
            }
        metrics = {
            k: {
                m: np.mean([e[k][m] for _, e in seed_outputs], axis=0)
                for m in seed_outputs[0][1][k]
            }
            for k in ("initial", *POLICIES)
        }
        gains = policy_gain({k: row["pair"].mean() for k, row in metrics.items()})
        draws[state] = policy_gain(
            {k: metrics[k]["pair"][indices].mean(axis=1) for k in POLICIES}
        )
        diff = metrics["source"]["ordinary"] - metrics["ordinary"]["ordinary"]
        states[state] = {
            "S": float(
                np.mean([d["source_sensitivity"].mean() for d, _ in seed_outputs])
            ),
            "single": float(np.mean([d["single"].mean() for d, _ in seed_outputs])),
            "test": {
                k: {m: float(v.mean()) for m, v in row.items()}
                for k, row in metrics.items()
            },
            "G": float(gains),
            "G_ci95": bounds(draws[state]),
            "pairwise_diff": {
                k: float((metrics["source"]["pair"] - metrics[k]["pair"]).mean())
                for k in ("ordinary", "order")
            },
            "ordinary_diff": float(diff.mean()),
            "ordinary_diff_ci95": bounds(diff[ordinary_indices].mean(axis=1)),
        }
    # 同一模型至少要有两个训练阶段通过单条阅读门槛，且来源敏感度相差至少 0.10，才能比较谁获益更多。
    # 若条件不足，某一阶段的正增益也不能验证“越忽略来源，交换训练越有用”。
    eligible = sorted(
        (s for s in STATES if states[s]["single"] >= 0.65), key=lambda s: states[s]["S"]
    )
    rule = {"eligible_states": eligible, "result": "inconclusive"}
    if len(eligible) >= 2:
        lo, hi = eligible[0], eligible[-1]
        span = states[hi]["S"] - states[lo]["S"]
        rule.update(weak=lo, strong=hi, span=span)
        if span >= 0.10:
            delta = states[lo]["G"] - states[hi]["G"]
            interval = bounds(draws[lo] - draws[hi])
            passed = (
                states[lo]["G"] >= 0.05
                and states[lo]["G_ci95"][0] > 0
                and delta >= 0.05
                and interval[0] > 0
                and states[lo]["ordinary_diff"] >= -0.02
            )
            rule.update(
                delta=delta,
                delta_ci95=interval,
                result="supported" if passed else "not_supported",
            )
    return {
        "states": states,
        "rule": rule,
        "per_seed": per_seed,
        "seconds": done["seconds"],
        "torch": rec["torch"],
    }


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    selected = args.parse_args().models
    sign = fingerprint()
    data = json.loads((OUT / "data.json").read_text())
    for name in selected:
        outcome = evaluate(name, data, sign)
        atomic_save(OUT / name / "analysis.json", outcome)
        print(name, outcome["rule"])
        for k, r in outcome["states"].items():
            print(
                k,
                "S, single, per-arm pair, G",
                *[
                    round(x, 4)
                    for x in [
                        r["S"],
                        r["single"],
                        *(r["test"][p]["pair"] for p in POLICIES),
                        r["G"],
                    ]
                ],
            )


if __name__ == "__main__":
    main()
