"""Rebuild the locked biography pairs from public parquet files and hashed page IDs."""

import argparse
import hashlib
import json
from pathlib import Path

from .fetch_assets import checksum
from .source_policy_data import ASSETS, OUT, ROOT, extract, key, normalize


def rebuild(assets, output):
    manifest = json.loads((ROOT / "reports/source-policy/page-ids.json").read_text())
    for name, digest in manifest["parquet_sha256"].items():
        if checksum(assets / "hotpot" / name) != digest:
            raise ValueError(f"Unexpected HotpotQA file: {name}")
    result = {}
    for train, splits in [(True, ("warm", "train")), (False, ("diagnostic", "test"))]:
        paths = (
            sorted((assets / "hotpot").glob("train-*.parquet"))
            if train
            else [assets / "hotpot/dev.parquet"]
        )
        records = {key(normalize(d["title"])): d for d in extract(paths, set())}
        for split in splits:
            result[split] = [
                {"pages": [records[h] for h in row["page_ids"]], **row["settings"]}
                for row in manifest["splits"][split]
            ]
    blob = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    if hashlib.sha256(blob).hexdigest() != manifest["document_sha256"]:
        raise ValueError("Reconstructed input differs from the recorded training data")
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists() and output.read_bytes() != blob:
        raise FileExistsError(output)
    tmp = output.with_suffix(".rebuild.tmp")
    tmp.write_bytes(blob)
    tmp.replace(output)
    print(manifest["document_sha256"], output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ASSETS)
    p.add_argument("--out", type=Path, default=OUT / "data.json")
    a = p.parse_args()
    rebuild(a.assets, a.out)
