# Independent temporal evaluation

This study was developed in the same research workspace as the existing Dream pilot, with fresh destination directories. The two public inputs use the following sources.

- SituatedQA: the official temporal test file at [the pinned revision](https://github.com/mikejqzhang/SituatedQA/tree/1ef854512fe0f692ca55f92ff2feedf3d7612eda). Each distributed question packet records its exact gold aliases, query date, independent evidence date, source URL, excerpt or verified paraphrase, and archived field/revision where applicable.
- TempLAMA: the authors’ [released facts](https://github.com/google-research/language/tree/master/language/templama) and [dataset paper](https://aclanthology.org/2022.tacl-1.15/). Frozen group IDs refer to one subject and one Wikidata relation per item. Annual evidence text is constructed from supplied facts.

From the `temporal/` directory, with Python 3.12 and NumPy installed, run:

```sh
python -m temporal_confirm.analysis selectors
python -m temporal_confirm.analysis situated
python -m temporal_confirm.analysis templama
python -m temporal_confirm.order_budget selectors
python -m temporal_confirm.order_budget situated
python -m temporal_confirm.order_budget templama
python -m temporal_confirm.audit
python -m temporal_confirm.report
```

Selectors use only the previous 35-question development logits. All comparisons recompute two-letter probabilities and native accuracy from first-token outputs, rather than importing published aggregate scores. The raw oracle and both-order API return paths are preserved, and the script verifies the model input hashes and archived numerical parity. Existing JSON outputs are write-protected against a non-identical reanalysis.

## Fresh two-option inference

Follow the [Dream setup](../../../interfaces/reports/interface-transfer/PORTABLE.md) from the repository root and use `temporal_confirm.verify_forward`. It supports all four states, checks input hashes and offers a complete forward pass with `--all`. The archived `inference.py` records the original experimental procedure, which requires the research run's intermediate checkpoints and engineering anchors.

The frozen question sets in `results/temporal-confirm/` are the inputs for replay and fresh inference. Repeating the initial web collection would also require training-page exclusions, the corresponding dated snapshots and the original source files. Live web contents can change.
