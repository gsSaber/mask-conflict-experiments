# Fresh Qwen and Dream model checks

The optional [trained-adapters.zip](https://github.com/gsSaber/mask-conflict-experiments/releases/download/v1.0.0/trained-adapters.zip) contains only the six small final adapters, not pretrained weights. Each of their 224 tensors was checked for exact equality with the original scientific checkpoint. The CPU replay works without adapters. To re-run a model, extract the ZIP into the repository root so the manifest and six .safetensors files are all in `adapters/`. Download the public base model from its pinned source. The sample commands assume the repository root and a 64 GiB Apple Silicon machine.

Use the common root uv environment for Tiny-A2D Qwen3. Install the separate Dream environment using the pinned requirements in core/environments/dream.txt, as described in core/docs/REPRODUCE.md. The Apple runtime uses torch 2.15.0 and Dream Transformers 4.46.2. The following three commands for Dream use the Python environment containing those dependencies.

```sh
(cd core && ../.venv/bin/python -m mask_conflict.fetch_assets --group qwen)
(cd interfaces && ../.venv/bin/python -m interface_transfer.portable_forward qwen 11 --weights ../core/results/pretrained-assets/qwen --adapters ../adapters)

uv venv --python 3.12 .venv-dream
uv pip install --python .venv-dream/bin/python torch==2.15.0
uv pip install --python .venv-dream/bin/python -r core/environments/dream.txt
(cd core && ../.venv-dream/bin/python -m large_models.download dream)
(cd interfaces && ../.venv-dream/bin/python -m interface_transfer.portable_forward dream 11 --weights ../core/weights/dream --adapters ../adapters)
```

Each check computes a fresh original-sized batch and compares it directly with the released numeric output. Add `--all` to cover all batches for that state. Qwen supports base and seeds 11, 22, 33; the candidate-free Dream test uses base and seed 11. The Dream CPU-stage materialization then MPS forward and Qwen native forward reuse modules in `core/`. The adapter-only file has different file bytes than the original optimizer-containing .pt, with identical trained tensor values. These are evaluation adapters, not training-resume checkpoints.

To retrain the three Qwen endpoints instead of using the optional adapter file, enter the `core` folder, fetch the Qwen and Hotpot groups, run `../.venv/bin/python rebuild_qwen_continuation_data.py`, and use `../.venv/bin/python -m mask_conflict.local_validation baseline --out results/qwen-temporal-training`. Then run `train --out results/qwen-temporal-training --scheme random --seed <seed>` through the same module with seeds 11, 22 and 33 and the default 160-step research schedule. The split-ID rebuild checks the entire serialized training, validation and test dataset against the exact hash used in the original continuation.

## Dream two-option evaluation

The [two-date verifier](../../../temporal/temporal_confirm/verify_forward.py) uses the same Dream environment and weights. Run these commands at the repository root.

```sh
(cd temporal && ../.venv-dream/bin/python -m temporal_confirm.verify_forward base --inputs-only)
(cd temporal && ../.venv-dream/bin/python -m temporal_confirm.verify_forward 11)
```

Use `base`, `11`, `22` or `33`. The first command checks all 924 prompt hashes for one state. The second checks all hashes, runs the first six examples in each test panel and compares the full-vocabulary top token, two option logits and log partition function. Add `--all` to run all 924 forwards per state. The two-option evaluation uses the 29- and 48-subject panels. It does not cover the separate 80-subject label intervention.
