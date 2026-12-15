# Core denoising experiments

The controlled experiments compare masked views of the same target. The natural-text experiments measure how an update on one view changes the model's predictions on other views in copy cloze and yes/no question answering.

## Rebuild the core results

From the repository root, use Python 3.12 and uv. Both commands inside `core/` use the environment installed at the repository root.

```sh
uv sync --locked --group pretrained
cd core
../.venv/bin/python -m analysis.reproduce
../.venv/bin/python -m pytest -q
```

The analysis reads [the recorded measurements](evidence/measurements.json.gz) and writes tables, plots and diagnostics to `core/artifacts/`. The file numbers reflect the original experiment order. The analysis and default tests run offline on CPU after installation. Three additional checks require public data and tokenizers.

For a short training run, from `core/` run

```sh
../.venv/bin/python -m mask_conflict.experiment --smoke --device cpu --out runs/smoke
```

## Reproduce the role-marker ablation

From `core/`, the first command summarizes the [per-seed measurements](evidence/marker-ablation.csv).
The second trains fresh models on CPU with one PyTorch thread and writes a new CSV.

```sh
../.venv/bin/python -m mask_conflict.marker_ablation --summarize evidence/marker-ablation.csv
../.venv/bin/python -m mask_conflict.marker_ablation --out runs/marker-ablation.csv
```

This follow-up crosses learned absolute positions (initial SD 0.02) and RoPE
with two input formats. `distinct` retains both source markers (9 tokens).
`removed` deletes both before training and evaluation (7 tokens). A separate
length control, `shared`, assigns the same token ID to both roles (9 tokens).
All formats keep the random slot order, both masks and the original view-specific
probabilities and Bayes losses. The sequence length changes the token count per
update, while the number of supervised targets stays fixed.

Each of seeds 11, 22, 33, 44 and 55 starts all six fits from matching
non-positional weights. The shorter absolute model uses the first seven position
vectors. Each fit uses 600 AdamW updates on the exact population, equal view
weights and the original cosine schedule. The CSV reports cross-entropy and
excess loss in nats per target. The summary reports means and sample standard
deviations across seeds.

## Locate the analysis for each result

| Question | Implementation | Output in `core/artifacts/` |
| --- | --- | --- |
| Does identifying the source change the error on unseen names and layouts? | [Controlled task](mask_conflict/experiment.py) and [named-source task](mask_conflict/text_experiment.py) | `table1-source-matching.csv` |
| Do minibatch pairing and source tags affect the loss plateau? | [Optimizer controls](mask_conflict/optimizer_controls.py) | `controls.pdf`, left panel |
| Does an update transfer when a repeated word supplies evidence? | [Copy selection](mask_conflict/public_data.py) and [native update](mask_conflict/native_probe.py) | `controls.pdf`, right panel |
| Do full-vocabulary and yes/no gradients agree? | [Target alignment](large_models/runtime.py) and [gradient decomposition](large_models/choice.py) | `table2-gradient-cosines.csv` and `choice-transfer-stability.csv` |
| What changes after random-mask continuation? | [Masking, training and held-out confirmation](large_models/training.py) | `table3-confirmation.csv` and `diagnostics.json` |

For the two additional Dream interventions, see the [score replay guide](../verification/replay/README.md). The [repository-wide replay](../replay.py) includes these checks and the core analysis.

The [training guide](docs/REPRODUCE.md) uses `core/` as its working directory and creates a separate environment there. It covers training order, devices, splits and downloads from pinned upstream revisions. The [protocols](docs/protocols/) record the design decisions and when follow-up analyses were introduced.

See [wording experiments](reports/template-controls-v1/REPRODUCE.md) to reproduce the template and speaker-identification contrasts from archived scores or to rerun their training.
