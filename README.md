# Masked denoising experiments

Experiments for *When Masked Denoising Updates Disagree*. We vary the evidence available to a model and the direction of its weight updates. This repository contains experiment implementations, evaluation records, frozen analysis protocols and numerical checks.

**Scope.** The offline replay works without access to any model or training machine. Three controlled studies can also be refitted on CPU. Two additional Dream interventions are available as score replays only. See [verification coverage and limitations](REPRODUCIBILITY.md) before interpreting a successful run.

## Start here

Use Python 3.12, [uv](https://docs.astral.sh/uv/) and a POSIX shell. From the repository root, run

```sh
uv sync --locked --group pretrained
.venv/bin/python replay.py
.venv/bin/python -m pytest -q
```

The first command installs the locked environment. The replay regenerates the core tables under `core/artifacts/`, recomputes the source, temporal and answer-format reports in temporary directories, checks both wording studies, and compares the outputs to their archived references. It verifies 17 hashes including two renderer-dependent PDFs. If a different platform renders PDFs differently, use `replay.py --numeric-only` for the remaining 15 checksums and all numeric checks. Keep Python assertions enabled.

For a quick check of the two Dream interventions with just NumPy, run `uv run --no-project --with numpy==2.5.4 python verification/replay/replay.py`. On the 80-subject TempLAMA panel, seed 11 answers both dates correctly for 48 subjects with raw records, 64 with date labels and 80 with filtering.

## Train or regenerate results

```sh
# Train and check 85 small models from scratch using fresh temporary directories.
.venv/bin/python refit.py

# Rebuild the five data plots in verification/figures/ from recorded measurements.
.venv/bin/python verification/plot_results.py
```

| Study | What to run |
| --- | --- |
| Controlled training, source matching, marker ablation, gradient noise | [Core experiments](core/README.md) and [training guide](core/docs/REPRODUCE.md) |
| Source-blind bound, reweighting, source swaps | [Analytic check](verification/minimax.py), [equal-risk protocol](verification/equalizer-protocol.md) and [source experiments](source/README.md) |
| Wording, template transfer and report attribution | [Replay and fresh training](core/reports/template-controls-v1/REPRODUCE.md) |
| Copy cloze, HotpotQA, adapter training and choice gradients | [Pinned data and model setup](core/docs/REPRODUCE.md) |
| Two-date selection, order and call budget | [Temporal evaluation](temporal/README.md) |
| Qwen transfer and Dream short answers | [Answer interfaces](interfaces/README.md) and [model checks](interfaces/reports/interface-transfer/PORTABLE.md) |
| Dream reporter and date-label interventions | [Score-level replay](verification/replay/README.md) |

## Optional adapters

[Download the six trained adapters](https://github.com/gsSaber/mask-conflict-experiments/releases/download/v1.0.0/trained-adapters.zip) for the earlier two-date tasks. The archive contains Dream and Qwen attention adapters for seeds 11, 22 and 33. It is unnecessary for the CPU replay.

```sh
curl -fL --retry 3 -o trained-adapters.zip https://github.com/gsSaber/mask-conflict-experiments/releases/download/v1.0.0/trained-adapters.zip
.venv/bin/python verification/verify_adapters.py trained-adapters.zip
unzip -n trained-adapters.zip
```

The [portable inference guide](interfaces/reports/interface-transfer/PORTABLE.md) explains how to obtain the pinned base checkpoints and compare fresh predictions on Apple Silicon. Large-model training has separate CUDA requirements. See [data and model attributions](THIRD_PARTY.md) for upstream sources and terms.
