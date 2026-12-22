"""Offline score replay for the date and reporter interventions. Python 3.8+, NumPy."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SEED, DRAWS = 20261213, 10000
# 双日期实验依次输出原始、顺序标签、正确角色、反向角色、筛选。
ARMS = ("raw", "neutral", "tag", "reverse", "filter")
STATES = ("base", "11")
# fresh 是 80 个新对象。另列 29 个旧对象，不能把两批数据拼起来计算主要结论。
PANELS = {"fresh": 80, "situated": 29}
SLOTS = list(itertools.product(range(4), range(4), range(2)))
VIEWS = "AB"


def require(ok, where):
    if not ok:
        raise ValueError("Check failed at " + where)


def check(actual, expected, where):
    """Compare only after replay. Reference numbers never enter an estimate."""
    if isinstance(expected, dict):
        require(set(actual) == set(expected), where + ": keys")
        for k in expected:
            check(actual[k], expected[k], where + "/" + k)
    elif isinstance(expected, list):
        require(len(actual) == len(expected), where + ": length")
        for i, (a, b) in enumerate(zip(actual, expected)):
            check(a, b, where + "/" + str(i))
    elif isinstance(expected, float):
        tol = 0 if where.endswith("p_exact") else 1e-10
        require(math.isclose(actual, expected, rel_tol=0, abs_tol=tol), where)
    else:
        require(actual == expected, where)


def draws(n):
    return np.random.default_rng(SEED).integers(n, size=(DRAWS, n))


def ci(x, ix):
    return np.quantile(x[ix].mean(axis=1), [.025, .975]).tolist()


# 同一对象在两种条件下各有一个成败值。对差值重采样，保留两种做法之间的配对关系。
def paired(a, b, ix):
    d = a.astype(int) - b.astype(int)
    w, l = int(sum(d > 0)), int(sum(d < 0))
    n = w + l
    # 精确检验只看两种做法一成一败的对象。不变的对象仍计入总准确率。
    tail = sum(math.comb(n, i) for i in range(min(w, l) + 1))
    return dict(n=len(a), wins=w, losses=l, ties=len(a)-n, delta=float(d.mean()),
                ci95=ci(d, ix), p_exact=min(1., 2 * tail / (2**n)))


def decisions(margins):
    # All input margins have already been oriented to the correct letter.
    p = 1 / (1 + np.exp(-margins))
    ok = p > .500001
    n = len(ok)
    ix = draws(n)
    # 第 3 维是两个日期。两个日期全对才计入 both，逐日期统计另记在 per_date。
    pair = {a: ok[:, j].all(axis=1) for j, a in enumerate(ARMS)}
    pairs = [("tag", a) for a in ARMS if a != "tag"] + [("filter", "raw")]
    results = {
        "both": {a: int(pair[a].sum()) for a in ARMS},
        "per_date": {a: int(ok[:, j].sum()) for j, a in enumerate(ARMS)},
        "ci95": {a: ci(pair[a], ix) for a in ARMS},
        "contrasts": {a + "-" + b: paired(pair[a], pair[b], ix) for a, b in pairs},
    }
    return results, pair, ok


def joint(c):
    return (all(c["tag-"+a]["delta"] >= .05 for a in ("raw", "neutral"))
            and all(c["tag-"+a]["ci95"][0] > 0 for a in ("raw", "neutral", "reverse")))


def temporal():
    with (ROOT / "temporal.csv").open(newline="", encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 2180, "temporal row count")
    out, extra, changed = {}, {}, []
    for panel, n in PANELS.items():
        layouts, ranks, pair = {}, {}, {}
        for state in STATES:
            key = panel + "/" + state
            # 按对象、提示条件、日期存储分数。先用空值占位，读完再核对是否存在缺项。
            z = np.full((n, len(ARMS), 2), np.nan)
            spot, older = np.full_like(z, np.nan), np.full_like(z, np.nan)
            rank = np.zeros_like(z, dtype=int)
            for row in rows:
                if (row["panel"], row["state"]) != (panel, state):
                    continue
                s, t, doc, order, r = [int(row[k]) for k in
                    ("subject", "date_index", "first_doc", "first_option", "hash_rank")]
                k = (s, ARMS.index(row["arm"]), t)
                require(0 <= s < n and {t, doc, order} <= {0, 1}, key + " layout")
                require(layouts.setdefault(s, (doc, order)) == (doc, order), key + " pairing")
                require(np.isnan(z[k]) and ranks.setdefault(k, r) == r, key + " unique row")
                rank[k] = r
                # 文件里保存的是 A 减 B 的分数差。若正确选项在第二位，就把符号翻过来，统一成正确项减错误项。
                sign = 1 if t == order else -1
                for x, field in ((z, "ab_margin"), (spot, "spot_fp32"), (older, "earlier_fp32")):
                    if row[field]:
                        x[k] = sign * float(row[field])
            require(np.isfinite(z).all() and sorted(rank.flat) == list(range(z.size)), key)
            counts = [list(layouts.values()).count(v) for v in itertools.product(range(2), repeat=2)]
            require(counts == ([20]*4 if panel == "fresh" else [8, 7, 7, 7]), key + " balance")
            result, pair[state], ok = decisions(z)
            close = abs(z) <= .10
            sample = sorted(rank[~close])[:4]
            mask = close | np.isin(rank, sample)
            require(np.array_equal(mask, np.isfinite(spot)), key + " spot selection")
            # 只替换做过高精度抽查的位置，用独立结果检查结论对数值精度是否敏感。
            alt, _, alt_ok = decisions(np.where(mask, spot, z))
            changed.extend([key, int(i), ARMS[j], int(t)] for i, j, t in np.argwhere(alt_ok != ok))
            result["spot"] = dict(n_close=int(close.sum()), sample=len(sample),
                                  changed=int((alt_ok != ok).sum()),
                                  max_margin_error=float(abs(z[mask]-spot[mask]).max()),
                                  counts=alt["both"], criteria=joint(alt["contrasts"]))
            if state == "11":
                result["spot_contrasts"] = alt["contrasts"]
            historical = np.zeros_like(mask)
            if panel == "situated":
                result["earlier"] = {}
                for a in ("raw", "filter"):
                    j = ARMS.index(a)
                    historical[:, j] = True
                    za, zb = z[:, j], older[:, j]
                    pa, pb = [1/(1+np.exp(-x)) for x in (za, zb)]
                    result["earlier"][a] = dict(n=pa.size,
                        max_margin_error=float(abs(za-zb).max()),
                        max_p_error=float(abs(pa-pb).max()),
                        changed=int(((pa > .500001) != (pb > .500001)).sum()))
            require(np.array_equal(np.isfinite(older), historical), key + " historical coverage")
            out[key] = result
        h = extra[panel] = {}
        base, end = pair["base"], pair["11"]
        # 先找出基础版答对但微调版答错的题组，再统计标记或筛选分别恢复了多少组。
        lost = base["raw"] & ~end["raw"]
        for a in ("raw", "tag", "filter"):
            b, e = base[a], end[a]
            h[a] = dict(retained=int((b & e).sum()), lost=int((b & ~e).sum()),
                        gained=int((~b & e).sum()), both_fail=int((~b & ~e).sum()))
            if a != "raw":
                h[a+"_recovered"] = int((lost & e).sum())
                d = (e.astype(int)-end["raw"]) - (b.astype(int)-base["raw"])
                h[a+"_interaction"] = dict(delta=float(d.mean()), ci95=ci(d, draws(n)))
    out["extra"] = extra
    require(sum(x["spot"]["n_close"] for k, x in out.items() if k != "extra") == 157
            and len(changed) == 3, "FP32 spot totals")
    return out, changed


# 四选一报告任务的 32 个线索组合来自四个初估、四个可见字母和两种可见位置，每个组合有两个视图。
def distribution():
    """Index cells by (S, V, visible slot, view, true letter)."""
    def channel(r):
        return np.where(np.eye(4, dtype=bool), r, (1-r)/3)
    joints = []
    for s, v, _ in SLOTS:
        # 给定真值，初估和报告独立。除以 8 来自均匀的四种真值和两个可见位置。
        joints.append([channel(.75)[s] * channel(r)[v] / 8 for r in (.95, .25)])
    joints = np.asarray(joints)
    mass = joints.sum(axis=-1)
    require(np.allclose(mass.sum(axis=0), 1), "view totals")
    # 先在四个真值上归一化，得到知道来源时的最优预测；合并视图后归一化得到忽略来源的基准。
    targets = joints / mass[:, :, None]
    pooled = joints.sum(axis=1) / mass.sum(axis=1)[:, None]
    return mass, targets, pooled[:, None, :]


MASS, TRUE, BLIND = distribution()


def log_probs(z):
    z = np.asarray(z, dtype=float).reshape(32, 2, 4)
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def risk(lp, q=TRUE):
    # 比较目标分布和模型预测，再按线索出现的概率加权，避免把罕见冲突与常见组合等量对待。
    kl = (q * (np.log(q)-lp)).sum(axis=-1)
    return dict(zip(VIEWS, (MASS * kl).sum(axis=0).tolist()))


def metrics(z):
    lp = log_probs(z)
    p = np.exp(lp)
    # 只在初步估计与可见报告冲突的 24 种组合中，检查改变可信者后模型偏好变化的方向。
    contrasts = [float((lp[i, 0, v]-lp[i, 0, s]) - (lp[i, 1, v]-lp[i, 1, s]))
                 for i, (s, v, _) in enumerate(SLOTS) if s != v]
    erased = (MASS[:, :, None]*p).sum(axis=1) / MASS.sum(axis=1)[:, None]
    gain = (MASS[:, :, None] * TRUE * (lp - np.log(erased[:, None, :]))).sum()/2
    return dict(risk=risk(lp), blind_kl=risk(lp, BLIND),
                response=float(np.mean(contrasts)), positive_contrasts=sum(x>0 for x in contrasts),
                tv=float(abs(p[:, 0]-p[:, 1]).sum(axis=1).mean()/2), erase_gain=float(gain))


def calibrated(probe, test):
    z = np.asarray(probe).reshape(32, 2, 4)
    lo, hi = 0., 20.
    for _ in range(60):
        mid = (lo+hi)/2
        slope = (MASS[:, :, None] * (np.exp(log_probs(mid*z))-TRUE) * z).sum()
        if slope > 0:
            hi = mid
        else:
            lo = mid
    best = TRUE.argmax(axis=-1)
    conflict = best[:, 0] != best[:, 1]
    ok = (test.argmax(axis=-1).reshape(32, 2) == best)[conflict]
    classes = test.argmax(axis=-1).reshape(32, 2)[conflict]
    return dict(inverse_T=mid, scaled=metrics(mid*test), conflict_cells=len(ok),
                top_switches=int((classes[:, 0] != classes[:, 1]).sum()),
                A_argmax=int(ok[:, 0].sum()), B_argmax=int(ok[:, 1].sum()),
                both_argmax=int(ok.all(axis=1).sum()))


def reading(s, cells):
    # For short reading, each ordered (first, second) letter pair is queried in turn.
    targets = np.array(list(itertools.permutations(range(4), 2)))
    z = np.asarray(s["short_reading"]).reshape(6, 12, 2, 4)
    both = (z.argmax(axis=-1) == targets).all(axis=2)
    interval = ci(both.mean(axis=1), draws(6))
    short = dict(both=int(both.sum()), n=72, by_names=both.sum(axis=1).tolist(),
                 mean=float(both.mean()), ci=interval,
                 pass_gate=bool(both.mean() >= .7 and interval[0] > .5))
    # Long reading rows iterate S then V, and ask for V then S.
    extra = {}
    for block in ("probe", "test"):
        z = cells[block+"-read"].reshape(12, 2, 4)
        extra[block] = int((z.argmax(axis=-1) == targets[:, ::-1]).all(axis=1).sum())
    return short, extra

def control(s):
    cells = {k: np.asarray(v) for k, v in s["cells"].items()}
    require(sum(len(x) for x in cells.values()) == 304, "controlled inputs")
    short, extra = reading(s, cells)
    stats = {k: metrics(z) for k, z in cells.items() if not k.endswith("-read")}
    raw = stats["test-raw"]
    scaled = calibrated(cells["probe-raw"], cells["test-raw"])
    updates = s["updates"]
    changes, harmful = {}, []
    # 这里使用已经存档的正反向扰动分数。实验只动最后一层原始注意力参数，复算本身不加载模型。
    for direction, radius in itertools.product(("A", "B", "joint"), (.002, .02)):
        label = direction + "/" + str(radius)
        values = []
        for sign in (-1, 1):
            step = updates[label + "/" + str(sign)]
            require(abs(step["displacement"]/radius-1) < 1e-9, "step size")
            values.append(risk(log_probs(step["logits"])))
        low, high = values
        # 每次都相对未加角色标签的原题计算变化。负数表示损失降低，中心差分用两侧位置复核方向。
        descent = {a: low[a] - raw["risk"][a] for a in VIEWS}
        central = {a: (low[a] - high[a])/2 for a in VIEWS}
        changes[label] = dict(step=descent, central=central)
        if direction != "joint":
            other = "B" if direction == "A" else "A"
            # 只有被更新的一边改善、另一边变差，而且两种算法方向一致，才计作该方向出现局部干扰。
            harmful.append(all(d[direction] < 0 < d[other] for d in (descent, central)))
    crit = dict(blind=max(raw["blind_kl"].values()) < .02, weak=abs(raw["response"]) <= .2,
                local=all(harmful), tag=all(stats["test-tag"]["risk"][v] < stats[k]["risk"][v]
                    for k in ("test-raw", "test-neutral") for v in VIEWS))
    fp = {k.split("-")[0]:float(abs(cells[k]-np.asarray(x)).max())
          for k, x in s["full_fp32"].items()}
    grad, old = s["derivative"], s["excluded_ledger"]
    require(max(fp.values()) < .002 and max(grad["direct_max_error"].values()) < 1e-9
            and grad["restored_max_err"] < 1e-9, "valid last block")
    ratios, slopes = {}, {}
    for i, v in enumerate(VIEWS):
        minus, plus = old["ce"][v]
        slope = (plus-minus)/.004
        ratios[v] = slope/old["norms"][i]
        lo, hi = grad["ce"][v]["1e-05"]
        error = abs((hi-lo)/2e-5/grad["norms"][i]-1)
        require(error < .001 and ratios[v] > 2, "probe derivative check")
        slopes[v] = dict(excluded_slope=slope, excluded_norm=old["norms"][i],
                         reference_relative_error=error)
    for backend, limit in (("primary", .1), ("fp32", .003)):
        a = s["anchor_summary"][backend]
        require(a["n"] == 12 and a["max_margin_error"] < limit and
                a["changed"] <= (1 if backend == "primary" else 0), "anchor record")
    return dict(short=short, extra_reading=extra, metrics=stats, changes=changes, criteria=crit,
                calibration=scaled, cosine=grad["cosine"], forward_errors=fp,
                excluded_ratios=ratios), slopes


def replay():
    for line in (ROOT/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name)
    results, changed = temporal()
    inputs = json.loads((ROOT/"controlled.json").read_text(encoding="ascii"))
    bad = inputs["excluded_fp32_attempt"]
    require(bad["n"] == 12 and bad["max_margin_error"] > .003, "failed precision attempt")
    slopes = {}
    for state in STATES:
        results["control/"+state], slopes[state] = control(inputs[state])
    # 全部估计完成后才读取预期统计量做交叉检查，预期值不参与估计。
    check(results, json.loads((ROOT/"expected.json").read_text(encoding="ascii")), "result")
    return dict(results=results, changed_rows=changed, derivatives=slopes, failed_anchor=bad)


def report(run):
    out = run["results"]
    print("Both dates correct in order:", *ARMS)
    for panel, state in itertools.product(PANELS, STATES):
        key = panel + "/" + state
        obj = out[key]
        print(key, "N =", PANELS[panel], *(obj["both"][a] for a in ARMS))
        for name, c in obj["contrasts"].items():
            lo, hi = c["ci95"]
            print(f'  {name:13} {100*c["delta"]:+7.2f} pp [{100*lo:+.2f}, {100*hi:+.2f}]'
                  f'  W/L/T {c["wins"]}/{c["losses"]}/{c["ties"]}   p={c["p_exact"]:.8g}')
    fresh = out["fresh/11"]
    print("Fresh subjects lost after adaptation and recovered by tagging / filtering:",
          out["extra"]["fresh"]["raw"]["lost"], out["extra"]["fresh"]["tag_recovered"],
          out["extra"]["fresh"]["filter_recovered"])
    print("FP32 spot check: 157 close + 16 additional, changes:", len(run["changed_rows"]))
    print("Fresh adapter spot sensitivity, tag-raw:", fresh["spot_contrasts"]["tag-raw"])
    print("Primary criterion, original / spot substitutions:",
          joint(fresh["contrasts"]), joint(fresh["spot_contrasts"]))
    for state in STATES:
        result = out["control/"+state]
        print(state, "short /72, long test /12:", result["short"]["both"],
              result["extra_reading"]["test"], "recorded gradient cosine:", result["cosine"])
        print("  Top-answer switches / both Bayes-optimal, out of 24:", result["calibration"]["top_switches"], result["calibration"]["both_argmax"])
        for arm in ARMS[:3]:
            m = result["metrics"]["test-"+arm]
            print(" ", arm, "risk and blind KL in A, B, then response:",
                  *[f"{x:.6f}" for x in (*m["risk"].values(), *m["blind_kl"].values(), m["response"])])
        for label, d in result["changes"].items():
            print(f"  {label:12} descent A B, central A B:",
                  *[f"{x:+.7f}" for x in (*d["step"].values(), *d["central"].values())])
        print("  Mechanism criteria:", result["criteria"])
        print("  Excluded MLX slope/norm:", result["excluded_ratios"])
        print("  Reference slope relative error:",
              *[f"{r['reference_relative_error']:.3g}" for r in run["derivatives"][state].values()])
    print("All replay checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit the complete checked results")
    args = parser.parse_args()
    verified = replay()
    if args.json:
        print(json.dumps(verified, allow_nan=False, indent=2))
    else:
        report(verified)
