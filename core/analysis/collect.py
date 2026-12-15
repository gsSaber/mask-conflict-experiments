"""Extract the measurements used in the paper; exclude text, weights and machine logs."""

import argparse
import gzip
import json
from pathlib import Path

CONTROL_SEEDS = [11, 22, 33, 44, 55]
ADAPTER_SEEDS = [11, 22, 33]
STAGES = ["informative", "null", "shared", "sham", "role", "only_A", "only_B", "long"]


def read(path):
    return json.loads(path.read_text())


def final_metrics(data):
    return data["snapshots"][str(data["steps"])]["test_new"]


def collect(small, dream, semantic, output, native_path, illada):
    source_matching = {}
    optimizer = {}
    exact = {}
    moments = {}
    for seed in CONTROL_SEEDS:
        text = read(small / "round2-text" / f"seed-{seed}.json")
        ablation = read(small / "round2-ablation" / f"seed-{seed}.json")
        source_matching[seed] = {}
        for stage in STAGES:
            metrics = final_metrics(
                (ablation if stage.startswith("only_") else text)[stage]
            )
            source_matching[seed][stage] = {
                v: {k: metrics[v][k] for k in ("excess", "hard_accuracy")} for v in "AB"
            }
        controls = read(small / "round3-optimizer" / f"seed-{seed}.json")
        optimizer[seed] = {
            method: {v: run["snapshots"]["600"]["test_new"][v]["excess"] for v in "AB"}
            for method, run in controls.items()
        }
        exact[seed] = {
            v: read(small / "pilot-v1" / f"informative-{seed}.json")["exact"][
                "snapshots"
            ]["600"]["metrics"][v]["excess"]
            for v in "AB"
        }
        moments[seed] = read(small / "review-moments" / f"seed-{seed}.json")
    cloze = {}
    for kind in ("mdlm", "diffugpt"):
        native = read(small / "round3-native" / f"{kind}-natural.json")
        cloze[kind] = {
            row["source"]: {v: row["row_delta"][v] for v in "AB"}
            for row in native["rows"]
            if row["radius"] == 0.02
        }
    confirmation = {}
    for state in ["base", *map(str, ADAPTER_SEEDS)]:
        path = (
            dream / "baseline-confirm.json"
            if state == "base"
            else dream / f"random-{state}" / "confirm-final.json"
        )
        data = read(path)
        confirmation[state] = {
            s: {
                v: {
                    k: data[s][v]["rows"][k]
                    for k in ("candidate_ce", "candidate_accuracy", "ce")
                }
                for v in "AB"
            }
            for s in ("0", "1")
        }
    geometry = {}
    transfer = {}
    for state in ["base", *map(str, ADAPTER_SEEDS)]:
        geometry[state] = read(semantic / state / "gradient-decomposition.json")
        # One directory in a new run; the archived run stored the sensitivity separately.
        paths = [semantic / state / "effects.json"]
        if (semantic / "small-radius" / state / "effects.json").is_file():
            paths.append(semantic / "small-radius" / state / "effects.json")
        entries = [row for path in paths for row in read(path)]
        if len(entries) != 9 or {(r["source"], r["radius"]) for r in entries} != {
            (v, r) for v in ("A", "B", "joint") for r in (0.002, 0.02, 0.1)
        }:
            raise ValueError("Expected all directions and three radii")
        transfer[state] = [
            {
                k: r[k]
                for k in ("source", "radius", "descent", "ascent", "central_choice_ce")
            }
            for r in entries
        ]
    denoising = {}
    for seed in ADAPTER_SEEDS:
        directory = dream / f"random-{seed}"
        evaluation = read(directory / "validation.json")
        denoising[seed] = {
            "steps": {
                step: row["denoising"]["rows"] for step, row in evaluation.items()
            },
            "best_step": read(directory / "completed.json")["best_step"],
        }
    screening = {}
    for name, directory in (("dream", dream), ("illada", illada)):
        baseline = read(directory / "baseline-val.json")
        screening[name] = {
            "gates": read(directory / "capability.json")["gates"],
            "wordings": {
                style: {
                    "A_accuracy": row["A"]["candidate_accuracy"],
                    "A_minus_B": row["evidence_accuracy_A_minus_B"],
                }
                for style, row in baseline.items()
            },
        }
    data = {
        "source_matching": source_matching,
        "optimizer": optimizer,
        "exact": exact,
        "gradient_moments": moments,
        "copy_loss_changes": cloze,
        "confirmation": confirmation,
        "geometry": geometry,
        "screening": screening,
        "denoising": denoising,
        "choice_transfer": transfer,
    }
    from .additional_tables import extract

    data["appendix_records"] = extract(small, native_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(
        gzip.compress(
            json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--small", type=Path, default=Path("results"))
    p.add_argument("--dream", type=Path, default=Path("runs/dream"))
    p.add_argument("--choice", type=Path, default=Path("runs/dream/choice"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--native", type=Path, default=Path("runs/dream/native-probe/effects.json")
    )
    p.add_argument("--illada", type=Path, default=Path("runs/illada"))
    a = p.parse_args()
    collect(a.small, a.dream, a.choice, a.output, a.native, a.illada)
