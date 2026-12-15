"""Seed-level records for the eight appendix tables, in manuscript order."""

import json
from statistics import mean


def load(path):
    return json.loads(path.read_text())


def extract(results, native_path):
    tables = {}

    def record(table, condition, **metrics):
        tables.setdefault(table, {}).setdefault(condition, []).append(metrics)

    for seed in (11, 22, 33, 44, 55):
        filename = f"seed-{seed}.json"
        aux = load(results / "review-role" / filename)
        for branch in ("none", "order", "source"):
            final = aux[branch]["600"]
            record(
                "auxiliary",
                branch,
                A=final["test"]["A"]["excess"],
                B=final["test"]["B"]["excess"],
                role_pct=100 * final["source_accuracy"],
                scrambled_pct=None,
            )
        if seed in (11, 22, 33):
            scrambled = load(results / "review-scramble" / filename)
            for branch, final in scrambled.items():
                if branch not in (
                    "original_source",
                    "scrambled_order",
                    "scrambled_source",
                ):
                    continue
                record(
                    "auxiliary",
                    branch,
                    A=final["test"]["A"]["excess"],
                    B=final["test"]["B"]["excess"],
                    role_pct=100 * final["source_accuracy"],
                    scrambled_pct=100 * final["scrambled_accuracy"],
                )
        for method, run in load(results / "round3-optimizer" / filename).items():
            final = run["snapshots"]["600"]["test_new"]
            record(
                "optimizer",
                method,
                A=final["A"]["excess"],
                B=final["B"]["excess"],
                negative_pct=100 * run["negative_fraction"],
            )
    for model in ("mdlm", "diffugpt"):
        directory = results / f"round3-{model}"
        zero = load(directory / "synthetic-zero.json")["test"]
        record("templates", f"{model}/zero", **{v: zero[v]["excess"] for v in "AB"})
        for seed in (11, 22, 33):
            synth = load(directory / f"synthetic-{seed}.json")
            for stage in ("base", "joint", "only_A", "only_B"):
                final = synth["base"] if stage == "base" else synth[stage]["test"]
                record(
                    "templates",
                    f"{model}/{stage}",
                    **{v: final[v]["excess"] for v in "AB"},
                )
            cont = load(results / "review-real-v2" / f"{model}-{seed}.json")
            for stage in (
                "zero",
                "answer_joint",
                "answer_A_only",
                "answer_B_only",
                "both_joint",
                "both_A_only",
                "both_B_only",
            ):
                final = (
                    cont["answer_joint"]["0"] if stage == "zero" else cont[stage]["160"]
                )
                record(
                    "continuation",
                    f"{model}/{stage}",
                    **{v: final[v]["nll"] for v in "AB"},
                )
        baseline = load(directory / "natural.json")["zero"]
        for metric in ("nll", "acc"):
            factor = 100 if metric == "acc" else 1
            record(
                "copy-baseline",
                f"{model}/{metric}",
                **{v: factor * baseline[v][metric] for v in "ABC"},
            )
        for update in load(results / "round3-native" / f"{model}-natural.json")["rows"]:
            if update["radius"] == 0.02:
                record(
                    "copy-updates",
                    f"{model}/{update['source']}",
                    **{v: 1000 * mean(update["row_delta"][v]) for v in "ABC"},
                )
    for model in ("mdlm", "diffugpt", "qwen", "qwen-chat"):
        file = (
            results / "review-chat-v2/qwen-chat.json"
            if model == "qwen-chat"
            else results / "review-evidence" / f"{model}-hotpot.json"
        )
        qa = load(file)
        sc = qa["candidate"]
        updates = {u["source"]: u for u in qa["updates"]["rows"] if u["radius"] == 0.02}
        record(
            "hotpot",
            model,
            ce_A=sc["A"]["nll"],
            ce_B=sc["B"]["nll"],
            accuracy_A_pct=100 * sc["A"]["acc"],
            accuracy_B_pct=100 * sc["B"]["acc"],
            A_to_B_millinats=1000 * mean(updates["A"]["row_delta"]["B"]),
            B_to_A_millinats=1000 * mean(updates["B"]["row_delta"]["A"]),
        )
    for row in load(native_path)["updates"]:
        if row["radius"] != 0.02:
            continue
        d = row["descent"]
        record(
            "dream-updates",
            row["source"],
            A_full=d["A"]["ce"]["mean"],
            B_full=d["B"]["ce"]["mean"],
            A_choice=d["A"]["candidate_ce"]["mean"],
            B_choice=d["B"]["candidate_ce"]["mean"],
        )
    return tables
