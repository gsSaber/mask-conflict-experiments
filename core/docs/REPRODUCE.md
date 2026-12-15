# Reproducing the experiments

Start in the `core/` directory. The commands below use a uv environment created inside it. For a single environment shared across studies, follow the [repository instructions](../../README.md). The two large checkpoints require different versions of Transformers and have separate environments. Run each experiment in a fresh output directory. Keep completed outputs for later stages. For a failed large-model training seed or probe, move its incomplete directory aside and rerun that stage.

## 1. Rebuild the figure, tables and diagnostics on CPU

```sh
uv sync --locked --group pretrained
.venv/bin/python -m analysis.reproduce
```

| Output in `artifacts/` | Inputs or interpretation |
|---|---|
| `controls.pdf`, `controls.png` | Five optimizer seeds and paired passage-level changes for the two copy-task checkpoints |
| `table1-source-matching.csv` | Five seeds per training condition |
| `table2-gradient-cosines.csv` | Original Dream checkpoint and fixed endpoints of three adapter seeds |
| `table3-confirmation.csv` | Paired bootstrap over 478 confirmation questions, averaging the three seeds within each question |
| `appendix-*.csv` | Auxiliary supervision, optimizer controls, pretrained templates, copy baselines and updates, continuation, small-checkpoint QA, Dream native updates |
| `diagnostics.json`, `choice-transfer-stability.csv` | Ability screens, fixed-mask denoising, paired choice CE change and the held-out transfer criterion at each endpoint and wording |

The included `evidence/measurements.json.gz` stores the measured inputs to this analysis. It includes per-seed controls and per-question confirmation scores. Finite-step choice measurements contain estimates and their paired intervals. To recompute intervals from individual predictions, rerun the choice probe. Logged training outputs, raw corpus text and model weights stay in local run directories.

## 2. Controlled training and small public checkpoints

```sh
.venv/bin/python -m mask_conflict.experiment --smoke --device cpu --out runs/smoke
.venv/bin/python -m mask_conflict.run controlled --device mps --list
.venv/bin/python -m mask_conflict.run controlled --device mps
.venv/bin/python -m mask_conflict.fetch_assets
.venv/bin/python -m mask_conflict.run pretrained --device mps
.venv/bin/python -m pytest -q
```

Use `cpu`, `mps` or `cuda` for the small experiments. The controlled group runs the finite population, fixed layout, text, optimizer, auxiliary and gradient-moment controls in dependency order. The pretrained group runs MDLM and DiffuGPT-S on the template and LAMBADA tasks, followed by native attention updates, continuation and the HotpotQA screen including Tiny-A2D Qwen3. Add `--list` to either group to see each underlying command. Outputs go into `results/`. The [asset manifest](../mask_conflict/fetch_assets.py) contains the corpus and model URLs and file hashes.

## 3. Prepare the large checkpoints and frozen splits

The reported CUDA screen and continuation used one RTX 6000D, PyTorch 2.8.0 with CUDA 12.8, and BF16 base weights. The FP32 native perturbations use more memory than BF16 training. Example setup on Linux with a compatible NVIDIA driver:

```sh
for model in dream illada; do
  uv venv --python 3.12 ".venv-$model"
  uv pip install --python ".venv-$model/bin/python" torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python ".venv-$model/bin/python" -r "environments/$model.txt"
done
.venv/bin/python -m mask_conflict.fetch_assets --group hotpot
for model in dream illada; do
  ".venv-$model/bin/python" -m large_models.download "$model"
  ".venv-$model/bin/python" -m large_models "$model" prepare
done
```

Weight revisions and hashes are in [model_specs](../data/model_specs/). To check just the data pipeline, use `--tokenizer-only` in the download step. `prepare` rebuilds tokenized questions from public HotpotQA distractor data and the ordered [split IDs](../data/splits/). It checks each entire serialized split collection against the hash of the input used in the paper.

| Checkpoint | Train | Validation | Probe | Comparison test | Confirmation | Additional choice test |
|---|---:|---:|---:|---:|---:|---:|
| iLLaDA-8B-Instruct | 850 | 124 | 122 | 180 | 488 | — |
| Dream-v0-Instruct-7B | 816 | 120 | 120 | 172 | 478 | 256 |

The iLLaDA run used only validation questions for the scientific screen and subsequent readout audit. The listed split sizes describe prepared data. The Dream confirmation set and additional choice test serve different analyses.

## 4. Screen, train and evaluate

```sh
.venv-illada/bin/python -m large_models illada screen
.venv-illada/bin/python -m large_models illada format-audit

.venv-dream/bin/python -m large_models dream screen
.venv-dream/bin/python -m large_models dream probe
for seed in 11 22 33; do
  .venv-dream/bin/python -m large_models dream train --seed "$seed"
done
.venv-dream/bin/python -m large_models dream confirm
for state in base 11 22 33; do
  .venv-dream/bin/python -m large_models dream choice --state "$state"
done
```

- **Screen.** The gate evaluates two wordings on validation. It requires A accuracy of at least 70%, an A–B gap of at least five percentage points, and a positive paired lower confidence bound, separately for each wording. iLLaDA failed this first-token test. Its additional validation-only audit uses eight generations from the pinned upstream sampler and evaluates a fixed empty reasoning prefix.
- **Probe.** Perturb the original final-block attention weights in FP32. The comparison test measures how full-vocabulary answer updates transfer to other masked views. The CUDA implementation evaluates the frozen backbone directly. Its runtime can differ from the original cached diagnostic.
- **Continuation.** Each Dream seed performs 400 AdamW updates. All 28 attention blocks receive rank-eight adapters. The random-mask objective excludes both declared specials and special added tokens, including chat delimiters. The code saves the terminal and validation-selected adapters separately. Confirmation scoring starts after all three training selections are fixed.
- **Choice.** Hold the adapters fixed and differentiate full, binary-choice and answer-set losses on the same 120 probe questions. Test finite updates on the separate 256-question split. Radii 0.02 and 0.1 were specified together. Radius 0.002 was added as a sensitivity check. All states, directions, signs and both wordings are retained.

The [Dream protocol](protocols/DREAM_VALIDATION_PROTOCOL.md) and [choice follow-up](protocols/SEMANTIC_GRADIENT_PROTOCOL.md) record the design decisions. In this release, all three choice radii live together in each state directory.

### Run the Dream choice probe on Apple Silicon

The original choice experiment used FP32 on a machine with 64 GiB of unified memory. The MPS implementation streams groups of frozen layers. It needs local disk space for the pinned weights and temporary per-batch activations. Each state's temporary activation directory is removed after the run.

```sh
uv venv --python 3.12 .venv-dream
uv pip install --python .venv-dream/bin/python torch==2.15.0
uv pip install --python .venv-dream/bin/python -r environments/dream.txt
.venv-dream/bin/python -m large_models.download dream
.venv/bin/python -m mask_conflict.fetch_assets --group hotpot
.venv-dream/bin/python -m large_models dream prepare
```

Copy `runs/dream/capability.json` from the completed CUDA screen. For trained states, also copy each corresponding `runs/dream/random-<seed>/latest.pt` from the 400-step CUDA continuation, preserving its relative path. Then run:

```sh
for state in base 11 22 33; do
  .venv-dream/bin/python -m large_models dream choice --device mps --state "$state"
done
```

## 5. Analyze newly measured runs

Gather the completed `results/`, `runs/dream/` and `runs/illada/` directories under the same checkout. If using MPS for the choice probes, this includes the four state directories under `runs/dream/choice/`.

```sh
.venv/bin/python -m analysis.collect --output artifacts/remeasured.json.gz
.venv/bin/python -m analysis.reproduce --evidence artifacts/remeasured.json.gz --out artifacts/remeasured
```

Compare these outputs with the replay in step 1. The serialized split hashes are exact checks. Model outputs can differ slightly across devices, libraries and numerical kernels. On the recorded data the original Dream A/B cosine is 0.9949 for full-vocabulary CE and 0.1905 for choice CE. Fixed-mask validation denoising falls from 3.163 to 1.956. The paired confirmation intervals for the A accuracy change include zero for both wordings.
