"""Check the public adapter archive before extracting it, using only Python 3.12."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def verify(path):
    ref = json.loads((ROOT / "interfaces/results/interface-transfer/adapter-export.json").read_text())
    with path.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != ref["artifact_sha256"]:
            raise ValueError("Archive checksum mismatch")
    with ZipFile(path) as z:
        manifest = json.loads(z.read("adapters/manifest.json"))
        if manifest != ref["files"] or len(manifest) != 6:
            raise ValueError("Unexpected adapter manifest")
        for name, spec in manifest.items():
            with z.open("adapters/" + name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
                    raise ValueError(f"Checksum mismatch in {name}")
    print("Verified the archive and all six adapter files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    verify(parser.parse_args().archive)
