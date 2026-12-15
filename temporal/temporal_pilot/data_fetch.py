"""Fetch historical English Wikipedia revisions for a manually specified relation catalog."""

from __future__ import annotations
from collections import defaultdict
from datetime import datetime
import hashlib, json, subprocess, time, unicodedata
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/temporal-pilot/data"
CACHE = DATA / "upstream" / "wiki"
SPEC = Path(__file__).with_name("data_sources.tsv")


def norm(t):
    return "".join(
        c for c in unicodedata.normalize("NFKD", str(t).casefold()) if c.isalnum()
    )


OFFICIAL_SHA = "1ef854512fe0f692ca55f92ff2feedf3d7612eda"
DEV_SHA256 = "d1e5bc51a1e775ed7ea569ff76368c0f54d180b49e81c251a22ff3dc7d57a8b7"


def official_dev():
    path = DATA / "upstream/temp.dev.jsonl"
    if not path.is_file():
        url = f"https://raw.githubusercontent.com/mikejqzhang/SituatedQA/{OFFICIAL_SHA}/data/qa_data/temp.dev.jsonl"
        path.parent.mkdir(exist_ok=True, parents=True)
        blob = subprocess.check_output(
            ["curl", "-fsSL", "--compressed", "--max-time", "120", url]
        )
        if hashlib.sha256(blob).hexdigest() != DEV_SHA256:
            raise ValueError("Unexpected official development file")
        temp = path.with_suffix(".download")
        temp.write_bytes(blob)
        temp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DEV_SHA256:
        raise ValueError(f"Changed official development file: {path}")
    return path


def qa():
    byid = defaultdict(list)
    for line in official_dev().read_text().splitlines():
        r = json.loads(line)
        if r["date_type"] != "sampled_date":
            continue
        try:
            date = datetime.strptime(r["date"], "%B %d, %Y").date().isoformat()
        except ValueError:
            continue
        if date < "2002-01-01":
            continue
        byid[str(r["id"])].append(dict(r, date=date))
    return byid


def cache_path(title, date):
    return CACHE / (
        hashlib.sha256((title + "|" + date).encode()).hexdigest()[:20] + ".json"
    )


def fetch(t):
    title, date = t
    file = cache_path(title, date)
    if file.exists():
        return
    params = dict(
        action="query",
        format="json",
        redirects=1,
        formatversion=2,
        titles=title,
        prop="revisions",
        rvstart=date + "T00:00:00Z",
        rvdir="older",
        rvlimit=1,
        rvslots="main",
        rvprop="content|ids|timestamp",
    )
    url = "https://en.wikipedia.org/w/api.php?" + urlencode(params)
    try:
        for attempt in range(4):
            cp = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--compressed",
                    "--max-time",
                    "22",
                    "-A",
                    "TemporalEvidenceResearch/1.0 (public SituatedQA revision study)",
                    url,
                ],
                capture_output=True,
                timeout=28,
            )
            if cp.returncode == 0 or (b"429" not in cp.stderr and attempt >= 1):
                break
            time.sleep(15 * (attempt + 1))
        if cp.returncode:
            raise ValueError(cp.stderr.decode()[:120])
        obj = json.loads(cp.stdout)
        page = obj["query"]["pages"][0]
        rev = page.get("revisions", [{}])[0]
        result = dict(
            title=page["title"],
            requested_title=title,
            target_date=date,
            id=rev.get("revid"),
            timestamp=rev.get("timestamp"),
            text=rev.get("slots", {}).get("main", {}).get("content", ""),
        )
        file.write_text(json.dumps(result, ensure_ascii=False))
    except Exception as err:
        print(title, date, str(err), flush=True)


def specs():
    return [
        (i, t, f.split(","))
        for i, t, f in [
            line.split("\t") for line in SPEC.read_text().strip().splitlines()
        ]
    ]


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    rows = qa()
    jobs = []
    for i, title, _ in specs():
        grouped = defaultdict(list)
        for r in rows[i]:
            grouped[norm(r["answer"][0])].append(r["date"])
        for dts in grouped.values():
            if not any(cache_path(title, d).exists() for d in dts):
                jobs.append((title, sorted(dts)[-1]))
    print(len(jobs), "revisions", flush=True)
    for j in jobs:
        fetch(j)
        time.sleep(1.0)
    print(
        "done", sum(cache_path(*j).exists() for j in jobs), "of", len(jobs), flush=True
    )
