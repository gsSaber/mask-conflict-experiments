"""Rebuild the data used by the second-family continuation from official HotpotQA shards."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import pyarrow.parquet as pq
from mask_conflict.local_data import source_records, tokenize_record
from mask_conflict.qwen_mdlm import get_qwen_tokens
from mask_conflict.fetch_assets import checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets", type=Path, default=Path("results/pretrained-assets")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/qwen-temporal-training/data.json")
    )
    args = parser.parse_args()
    spec = json.loads(
        Path(__file__).with_name("qwen-continuation-splits.json").read_text()
    )
    for name, h in spec["asset_sha256"].items():
        assert checksum(args.assets / name) == h
    tk, mask = get_qwen_tokens(args.assets)
    found = {}
    wanted = {q for ids in spec["splits"].values() for q in ids}
    with tempfile.TemporaryDirectory() as tmp:
        for shard in ("dev.parquet", "train-00000.parquet", "train-00001.parquet"):
            data = pq.read_table(
                args.assets / "hotpot" / shard, filters=[("id", "in", sorted(wanted))]
            )
            small = Path(tmp) / shard
            pq.write_table(data, small)
            for raw in source_records(small):
                r = tokenize_record(raw, tk, mask)
                assert r is not None and r["id"] not in found
                found[r["id"]] = r
    assert set(found) == wanted
    obj = {k: [found[i] for i in ids] for k, ids in spec["splits"].items()}
    blob = (
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()
    assert hashlib.sha256(blob).hexdigest() == spec["data_sha256"]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.out.exists() and args.out.read_bytes() != blob:
        raise FileExistsError(args.out)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.replace(args.out)
    print("Verified", spec["data_sha256"], args.out)


if __name__ == "__main__":
    main()
