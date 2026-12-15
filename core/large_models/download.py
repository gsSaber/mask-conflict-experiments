"""Download one pinned snapshot (or just tokenizer/config code) and check SHA-256."""

import argparse
import json
from pathlib import Path

from mask_conflict.fetch_assets import checksum


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("dream", "illada"))
    p.add_argument("--tokenizer-only", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root / "data/model_specs" / f"{a.kind}.json").read_text())
    out = a.output or root / "weights" / a.kind
    files = dict(spec["config_files"])
    if not a.tokenizer_only:
        files.update({n: i["sha256"] for n, i in spec["files"].items()})
    from huggingface_hub import snapshot_download

    snapshot_download(
        spec["repo"],
        revision=spec["revision"],
        local_dir=out,
        allow_patterns=list(files),
    )
    for name, expected in files.items():
        if checksum(out / name) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    print(f"Verified {len(files)} files in {out}")


if __name__ == "__main__":
    main()
