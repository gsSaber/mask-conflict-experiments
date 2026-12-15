# Reproduction

To recompute the summaries directly, work in `source/` and run `uv sync --locked --group pretrained` there. The [repository replay](../../../README.md) runs these analyses in a temporary copy using the root environment.

```sh
.venv/bin/python -m mask_conflict.mixture_prediction --summarize
```

Every saved cell includes a protocol/source fingerprint, its complete predicted distribution for the sorted 32 contexts in each view, and expected risks. A rerun reuses completed matching cells. For a clean stage-one rerun choose a new directory with `--out`.

The next block documents the original research run. It requires HotpotQA shards, prior support-page exclusions and the pinned small-model assets. For this release, skip to the portable rebuild below.

```sh
.venv/bin/python -m mask_conflict.source_policy_data
for model in mdlm diffugpt qwen; do
  .venv/bin/python -m mask_conflict.source_policy "$model"
done
.venv/bin/python -m mask_conflict.source_policy_analysis
```

The source policy protocol lives in `reports/source-policy/PROTOCOL.md`. Per-seed per-question yes probabilities, source fingerprints, matched nonpadding budgets, and derived estimates are in `results/source-policy/`. Frozen prefixes are computed once per family; the native target logits are checked against a full forward on the first batch of each split. The confirmatory family is Qwen. Model outcomes are conditional on three adaptation seeds.

## Portable rebuild

The companion archive uses the original source files for fitting. It includes hashed page IDs and the exact pairing/settings in `reports/source-policy/page-ids.json`; this reproduces the 1,408 excerpts from the public corpus without the historical exclusions directory. In the extracted archive:

```sh
uv sync --locked --group pretrained
.venv/bin/python -m mask_conflict.fetch_assets --group hotpot
.venv/bin/python -m mask_conflict.source_policy_rebuild
.venv/bin/python -m mask_conflict.source_policy_analysis
.venv/bin/python -m mask_conflict.source_policy_report
.venv/bin/python -m mask_conflict.mixture_report
```

Numerical outcomes are included under `results/`. Use the existing records to replay summaries. For completely new fits, move the existing three family result directories (each includes a completion marker) to an archive before rerunning the model loop above. Use a new `--out` directory for fresh finite-population runs. To fit the models in the archive, run the asset downloader again with `--group mdlm`, `--group diffugpt` and `--group qwen`. Numerical replay only needs the HotpotQA group. The corrected diagnostic pairs and the document-only replacement rule are described in `reports/source-policy/DATA_CORRECTION.md`. The original author-side selection script in the research workspace also uses historical page exclusions. The portable rebuild uses the final frozen page IDs and exact data hash instead.
