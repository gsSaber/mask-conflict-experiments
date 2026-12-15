"""Immutable inputs and atomic standard JSON for the confirmation study."""

import hashlib
import json
from pathlib import Path
import unicodedata
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/temporal-confirm"
REPORT = ROOT / "reports/temporal-confirm"
PILOT = ROOT / "results/temporal-pilot"
STATES = ("base", "11", "22", "33")


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm(s):
    return " ".join(
        re.findall(
            r"[a-z0-9]+",
            unicodedata.normalize("NFKD", str(s))
            .encode("ascii", "ignore")
            .decode()
            .lower(),
        )
    )


def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if p.exists() and p.read_text() != raw:
        raise FileExistsError(p)
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(raw)
    t.replace(p)


def titles_from_training():
    d = read(ROOT / "results/remote-validation/dream7b/training-v2/data.json")
    return {norm(t) for row in d["train"] for t in row["titles"]}
