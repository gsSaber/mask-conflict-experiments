# Replaying and rerunning the wording experiments

Run `uv sync --locked --group pretrained` at the repository root. The commands below start in `core/` and use that shared environment.

## Offline replay

```sh
../.venv/bin/python -B verify_wording.py
```

The verifier reads [the archived scores](../../evidence/wording/) and checks their digests. It then rebuilds the two summaries and 128 subgroup estimates in [the reference results](../../../verification/wording-evidence/). It compares numeric estimates and interval endpoints to an absolute tolerance of 1e-10. No model files, downloads or writes are required.

- **Controls.** Six combinations of denoiser and training prompt each contain synthetic test inputs and float32 four-option log probabilities. The archive includes the baseline, three seeds after 160 steps, their joint and single-view continuations, and the cross-prompt tests. The script recomputes KL, signed log odds, scores for identifying both speakers, and the bootstrap contrasts. Step measurements and schedule digests are recorded values. The script checks the central differences and reclassifies interference from the two signed steps. The previous 384-item overlap counts come from the original input audit.
- **Expanded evaluation.** The same 18 final joint adapters were evaluated on 4,800 synthetic examples and 1,536 paired speaker queries. The arrays contain candidate log probabilities for two previous and six new phrasings. Each bootstrap draw keeps all rotations and seeds of the same record together. The sensitivity analysis excludes inputs matching the earlier test set.

The [first protocol](PROTOCOL.md) and [expanded protocol](../template-width-v2/PROTOCOL.md) describe the fixed settings. The [examples](../template-width-v2/WORDINGS.md) show the six new prompt families.

## Fresh fits and forwards

Use a fresh checkout for training. The original runs used Apple MPS, FP32 and three adapter seeds per prompt. Both runners also accept `--device cpu`. Use the same device throughout and expect differences in floating-point results across devices. The run locks use POSIX file locking.

First generate the baseline scores for both models. Skip this block if the [core pretrained experiments](../../docs/REPRODUCE.md) already produced complete `results/round3-mdlm/` and `results/round3-diffugpt/` runs with the pinned assets present.

```sh
for group in mdlm diffugpt lambada.jsonl; do
  ../.venv/bin/python -m mask_conflict.fetch_assets --group "$group"
done
for model in mdlm diffugpt; do
  ../.venv/bin/python -m mask_conflict.public_experiment --kind "$model" --device mps --out "results/round3-$model"
done
```

Verify the generated data, train the three prompt conditions, and evaluate the frozen adapters. The smoke test in the first stage uses its own destination. The full run is needed before the second stage.

```sh
mkdir -p results/template-controls-v1
../.venv/bin/python -m mask_conflict.template_controls_verify > results/template-controls-v1/data-verification.json
../.venv/bin/python -m mask_conflict.template_controls_run --smoke
../.venv/bin/python -m mask_conflict.template_controls_run
../.venv/bin/python -m mask_conflict.template_controls_postcheck
../.venv/bin/python -m mask_conflict.template_controls_verify --forward-run results/template-controls-v1
../.venv/bin/python -m mask_conflict.template_controls_report --out results/template-controls-v1 --report reports/template-controls-v1
../.venv/bin/python -m mask_conflict.template_width_run
../.venv/bin/python -m mask_conflict.template_width_verify
../.venv/bin/python -m mask_conflict.template_width_report
```

Compare the two new `reports/template-*/summary.json` files with the archived `adapter-controls.json` and `expanded.json`. The offline verifier always uses the shipped archives. To compact a completed first-stage run into a separate directory, run `../.venv/bin/python -m mask_conflict.template_archive results/template-controls-v1 artifacts/wording-controls`.
