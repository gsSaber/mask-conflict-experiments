"""One entry point for the two public large-checkpoint experiments."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["dream", "illada"])
    parser.add_argument(
        "action",
        choices=[
            "prepare",
            "screen",
            "format-audit",
            "probe",
            "train",
            "confirm",
            "choice",
        ],
    )
    parser.add_argument(
        "--weights", type=Path, help="Pinned local Hugging Face snapshot"
    )
    parser.add_argument(
        "--assets", type=Path, default=Path("results/pretrained-assets")
    )
    parser.add_argument(
        "--run", type=Path, help="Writable run directory; defaults to runs/<kind>"
    )
    parser.add_argument("--seed", type=int, choices=[11, 22, 33])
    parser.add_argument("--state", choices=["base", "11", "22", "33"], default="base")
    parser.add_argument(
        "--device",
        choices=["cuda", "mps"],
        default="cuda",
        help="MPS is available for the streamed Dream choice experiment.",
    )
    args = parser.parse_args()
    if args.device == "mps" and args.action not in ("choice", "prepare"):
        parser.error(
            "Use CUDA for screening/training; MPS supports the frozen choice probe."
        )
    weights = args.weights or ROOT / "weights" / args.kind
    run = args.run or ROOT / "runs" / args.kind
    if args.action == "prepare":
        from .data import prepare

        prepare(args.kind, weights, args.assets, run, ROOT / "data/splits")
        return
    if args.kind == "illada" and args.action not in ("screen", "format-audit"):
        parser.error(
            "The iLLaDA experiment stops after the ability screen and readout audit."
        )
    from .runtime import load, save

    if args.action in ("screen", "format-audit"):
        import torch

        from .evaluate import evaluate

        rows = json.loads((run / "data.json").read_text())["val"]
        model, tokenizer = load(weights, args.kind, torch.bfloat16)
        if args.action == "format-audit":
            if args.kind != "illada":
                parser.error("format-audit is specific to iLLaDA.")
            from .illada import format_audit

            format_audit(model, tokenizer, rows, run)
            return
        result = evaluate(model, tokenizer, rows)
        gates = {
            style: (
                metrics["A"]["candidate_accuracy"]["mean"] >= 0.70
                and metrics["evidence_accuracy_A_minus_B"]["mean"] >= 0.05
                and metrics["evidence_accuracy_A_minus_B"]["ci95"][0] > 0
            )
            for style, metrics in result.items()
        }
        save(run / "baseline-val.json", result)
        save(run / "capability.json", {"passed": all(gates.values()), "gates": gates})
        return
    if not json.loads((run / "capability.json").read_text())["passed"]:
        parser.error("The checkpoint failed the pre-specified validation screen.")
    if args.action == "probe":
        from .native import native_probe

        native_probe(run, weights)
    elif args.action == "choice":
        from .choice import choice_probe

        choice_probe(run, weights, args.state, args.device)
    else:
        from .training import confirm, train

        if args.action == "confirm":
            confirm(run, weights)
        else:
            if args.seed is None:
                parser.error("train requires --seed")
            train(run, weights, args.seed)


if __name__ == "__main__":
    main()
