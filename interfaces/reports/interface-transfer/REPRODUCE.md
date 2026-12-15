# Reproduction

The two held-out panels and all four Dream letter scores are the immutable inputs from the previous confirmation. This follow-up measures new Qwen checkpoint scores and new Dream direct generations using those same panels. No examples were added. A separate selector uses the complete old 35-question development sample; those 35 questions never contribute to the reported test outcomes.

## Numerical replay on CPU

From the `interfaces/` directory, use Python 3.12 with NumPy. All probabilities, first tokens, open answers, aliases, completed-run signatures and frozen study records are supplied. The following commands independently reconstruct the effect sizes and tables without reaching the internet or loading a model:

```sh
python -m interface_transfer.analysis qwen
python -m interface_transfer.layout
python -m interface_transfer.analysis generation
python -m interface_transfer.decision
python -m interface_transfer.presentation
python -m interface_transfer.report
```

The archive retains UTF-8 output text and native token IDs (including any suffix after an end token). See PROTOCOL.md for primary interpretation, GENERATION_SELECTION.md for the supplemental development decision, and READOUT_DIAGNOSTIC.md for the exploratory algebraic decomposition. Qwen source revision is c8d24a3f4adaeef46881b450e1bf7d1005203bd7. The Dream generator is the pinned upstream implementation distributed with the Dream checkpoint, invoked through its own diffusion_generate method.

## Fresh model checks

Use [the portable forward commands](PORTABLE.md) to verify Qwen letter choices and Dream free generation. These commands compare new predictions with the frozen outputs and do not overwrite them.

The earlier `generate.py`, `qwen.py`, `audit.py` and `open_select.py` record how the original batches were collected. They used intermediate training outputs, engineering anchors and a research-specific directory layout. Use `portable_forward.py` for the public adapters.

Primary sources: [Dream checkpoint](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B), [Tiny-A2D checkpoint](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1), [SituatedQA](https://aclanthology.org/2021.emnlp-main.586/), [TempLAMA](https://aclanthology.org/2022.tacl-1.15/).

The vector comparison can be rebuilt with Matplotlib via `python -m interface_transfer.figure`. Saved model outputs are sufficient.
