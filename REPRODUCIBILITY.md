# Verification and limitations

## Offline checks

The root [replay](replay.py) uses recorded scores for trained models. It derives the analytic minimax value, recomputes risks for all 15 equalizer fits, checks the 30 marker runs, verifies study summaries and confidence intervals, and validates the [reference hashes](checks/expected.json). The two wording studies check two summaries and 128 wording/domain contrasts. An archive can establish what a recorded prediction implies without establishing how the prediction was produced.

The [CPU refit check](refit.py) trains 30 position/marker fits, 15 equalizer fits and 40 mixture fits without reusing their trained states. It compares float fields to the archived values at absolute tolerance 1e-7. Different numerical libraries, devices or kernels can produce differences. A refit failure needs investigation even if the offline replay passes.

## Release verification

The following checks were run locally with Python 3.12 on Apple Silicon. The main environment uses the root lockfile and PyTorch 2.15.0. The Dream forward checks used a separate environment with Transformers 4.46.2, tokenizers 0.20.3 and safetensors 0.8.0. The historical CUDA requirements are separate.

| Experiment | What was checked | Remaining scope |
| --- | --- | --- |
| Finite population, role markers, equal risk | All 85 CPU refits matched the saved measurements. The original informative and null pilot also ran for five seeds each. | Reproducing every subsequent model continuation requires separate runs. |
| Name matching, batch noise and auxiliary classifiers | Regenerated tables and plots from per-seed records. | Full training paths are documented in the core guide. |
| Wording and template transfer | Verified both wording summaries, 128 subgroup results, regenerated synthetic records and sampled forward scores. | The 18 wording adapters must be trained locally for new predictions. |
| Copy cloze and HotpotQA | Rebuilt the evidence tables, paired intervals and choice diagnostics. Pinned corpora and tokenizers enabled the optional tests. | Full training and all gradient probes were not repeated. |
| Large-model data | Rebuilt the Dream training, validation, probe, test and confirmation splits, the 256-question choice split, iLLaDA splits and Qwen training data. Serialized SHA-256 checks passed. | Large-model screening and 400-step Dream training require CUDA. |
| Source-swap training | Reconstructed 704 biography pairs from HotpotQA, checked the input hash and replayed per-question scores for the training comparisons. | The 81 fitted branches were not retrained. |
| Dream two-option temporal selection | All 3,696 input hashes matched across the four states. A forward sample of six examples per panel and state matched all 48 top tokens. Maximum absolute logit or log-partition difference was below 0.000004. | Use the full forward option to check every score. |
| Qwen two-option transfer | All 3,696 test examples across four states matched the saved top tokens and two option logits. | These checks used the trained adapters. |
| Dream short answers | All 616 test prompt hashes matched. Twelve fresh generations, six per state, matched every generated token. | Use the full forward option to check all generated outputs. |
| Dream reporter and new date interventions | Replayed conditional probabilities, losses, finite differences, pair outcomes, bootstrap intervals and precision checks from the archived inputs to the analysis. | The exact model runner, prompts and raw records for these two interventions are unavailable in this release. Independent end-to-end inference, including reconstruction of the new 80-subject panel and the original gradient calculations, is unverified. |

The 48-subject TempLAMA checkpoint-selection set and the 80-subject date-label set are distinct. The first has frozen question packets and a forward verifier. The second has anonymized scores. See [the intervention data format](verification/replay/README.md).

## Run optional checks

Use the root environment for the following commands. The download step obtains several gigabytes of pinned public assets.

```sh
(cd core && ../.venv/bin/python -m mask_conflict.fetch_assets)
(cd core && ../.venv/bin/python -m mask_conflict.fetch_assets --check-only)
(cd core && ../.venv/bin/python -m pytest -q -rs tests)
(cd source && ../.venv/bin/python -m pytest -q -rs tests)
(cd core && ../.venv/bin/python rebuild_qwen_continuation_data.py)
(cd source && ../.venv/bin/python -m mask_conflict.source_policy_rebuild --assets ../core/results/pretrained-assets)
```

In the release check 24 core tests and 5 source tests passed with pinned assets and Apple MPS. Running the study suites separately shows skipped cases. Three core cases need local data or tokenizers and an additional device case needs MPS. The root test suite wraps both studies in separate processes to isolate their differing package versions.

For fresh runs, follow the [training guide](core/docs/REPRODUCE.md) and [portable model checks](interfaces/reports/interface-transfer/PORTABLE.md). The historical collection scripts preserve experiment definitions and refer to intermediate training outputs. The supported public entry points for the earlier temporal panels are `temporal_confirm.verify_forward` and `interface_transfer.portable_forward`. The [interface provenance note](interfaces/README.md#provenance) describes a pre-existing analysis-script digest discrepancy. The release replay independently checks the regenerated outputs.
