# Checkpoint selection across answer formats

[Results](reports/interface-transfer/RESULTS.md) · [Protocol](reports/interface-transfer/PROTOCOL.md) · [Numerical replay](reports/interface-transfer/REPRODUCE.md) · [Fresh inference](reports/interface-transfer/PORTABLE.md)

This study compares Qwen checkpoint scores and Dream short-answer generations on the two fixed temporal panels. Recorded scores, generated tokens, aliases and paired comparisons are included.

For the CPU replay, run `.venv/bin/python replay.py` from the repository root. To run individual analysis modules, activate that environment and use this directory as the working directory. Fresh inference requires the pinned base models and adapters.

## Provenance

The archived [code manifest](results/interface-transfer/code.sha256) records a different digest for `interface_transfer/analysis.py` than the copy distributed with these results. The distributed file has SHA-256 `00f57c0de48e40ca5acc10bfec6c29ef2fcf378413baf9bc0957bc3b04f19a35`. The original manifest is preserved. The [replay checks](../checks/expected.json) independently verify the regenerated outputs from this copy.
