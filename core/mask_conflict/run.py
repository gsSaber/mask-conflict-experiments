"""Run the published small-model experiments in dependency order."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("controlled", "pretrained"))
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--assets", type=Path, default=Path("results/pretrained-assets"))
    p.add_argument(
        "--list", action="store_true", help="Show the execution order without computing"
    )
    args = p.parse_args()
    base = args.results

    def run(module, directory, *extra):
        command = [
            sys.executable,
            "-m",
            "mask_conflict." + module,
            "--device",
            args.device,
            "--out",
            str(base / directory),
            *map(str, extra),
        ]
        if args.list:
            print(" ".join(command))
        else:
            subprocess.run(command, check=True)

    # 姓名匹配实验先生成检查点，后续单边训练与优化器对照复用这些起点。
    if args.group == "controlled":
        run("experiment", "pilot-v1")
        run("followup", "followup-v1", "--original", base / "pilot-v1")
        run("layout_control", "layout-v1")
        run("position", "round2-position")
        run("text_experiment", "round2-text")
        for module, directory in [
            ("text_ablation", "round2-ablation"),
            ("optimizer_controls", "round3-optimizer"),
            ("learned_role", "review-role"),
            ("role_scramble", "review-scramble"),
            ("gradient_moments", "review-moments"),
        ]:
            run(module, directory, "--original", base / "round2-text")
    else:
        # 预训练组先建立两种模型的基线和缓存，再做单步扰动、联合训练及问答对照。
        for kind in ("mdlm", "diffugpt"):
            run(
                "public_experiment",
                "round3-" + kind,
                "--kind",
                kind,
                "--assets",
                args.assets,
            )
        for module, directory in [
            ("native_probe", "round3-native"),
            ("real_training", "review-real-v2"),
            ("annotated_evidence", "review-evidence"),
        ]:
            run(module, directory, "--results", base, "--assets", args.assets)
        run(
            "chat_check",
            "review-chat-v2",
            "--evidence",
            base / "review-evidence",
            "--assets",
            args.assets,
        )


if __name__ == "__main__":
    main()
