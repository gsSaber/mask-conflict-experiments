"""Acquire dated Wikimedia records for an explicit, model-blind test question catalog."""

from collections import defaultdict
from datetime import datetime
import hashlib, itertools, json, re, subprocess, time
from urllib.parse import urlencode
from pathlib import Path
from temporal_pilot.data_build import infobox_fields, plain
from .common import ROOT, OUT, PILOT, norm, read, save, titles_from_training

CACHE = OUT / "upstream/wiki"


def queryrows():
    data = defaultdict(list)
    for line in (OUT / "upstream/situated-test.jsonl").open():
        r = json.loads(line)
        raw = r["date"]
        if raw.isdigit() and len(raw) == 4:
            day = raw + "-12-31"
        else:
            try:
                day = datetime.strptime(raw, "%B %d, %Y").date().isoformat()
            except ValueError:
                continue
        if "2002-01-01" <= day and r["answer"]:
            data[str(r["id"])].append(dict(r, iso=day))
    return data


def catalog():
    old = {
        norm(p["cluster"].replace("enwiki:", ""))
        for p in read(PILOT / "data/pairs.json")
    }
    old |= {
        norm(l.split("\t")[1])
        for l in (ROOT / "temporal_pilot/data_sources.tsv").read_text().splitlines()
    }
    old |= titles_from_training()
    for l in Path(__file__).with_name("catalog.tsv").read_text().splitlines():
        i, title, label, fields = l.split("\t")
        if norm(title) not in old:
            yield i, title, label, fields.split(",")


def cache(title, day):
    return CACHE / (
        hashlib.sha256((title + "|" + day).encode()).hexdigest()[:24] + ".json"
    )


def get(title, day):
    f = cache(title, day)
    if f.exists():
        return read(f)
    url = "https://en.wikipedia.org/w/api.php?" + urlencode(
        dict(
            action="query",
            format="json",
            formatversion="2",
            redirects="1",
            titles=title,
            prop="revisions",
            rvstart=day + "T00:00:00Z",
            rvdir="older",
            rvlimit=1,
            rvslots="main",
            rvprop="content|ids|timestamp",
        )
    )
    for attempt in range(3):
        r = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--compressed",
                "--max-time",
                "16",
                "-A",
                "TemporalEvidenceResearch/1.0 (reproducible academic QA evaluation)",
                url,
            ],
            capture_output=True,
        )
        if r.returncode == 0:
            break
        if b"429" not in r.stderr:
            return None
        time.sleep(12 * (attempt + 1))
    if r.returncode:
        return None
    try:
        obj = json.loads(r.stdout)["query"]["pages"][0]
        rev = obj.get("revisions", [{}])[0]
    except (ValueError, KeyError):
        return None
    doc = dict(
        title=obj["title"],
        timestamp=rev.get("timestamp"),
        revision=rev.get("revid"),
        text=rev.get("slots", {}).get("main", {}).get("content", ""),
    )
    save(f, doc)
    return doc


def match(value, alias):
    s = norm(value)
    a = norm(alias)
    if len(a) == 0 or not s:
        return False
    if re.fullmatch(r"[0-9,]+", alias):
        clean = lambda x: re.sub(r"(?<=\d),(?=\d)", "", x)
        return clean(value).strip() == clean(alias).strip()
    if len(a) < 3:
        return False
    return " " + a + " " in " " + s + " "


def inspect_record(spec, r, doc):
    i, title, label, fields = spec
    if not doc or not doc["revision"]:
        return
    table = infobox_fields(doc["text"])
    for key in fields:
        k = re.sub("[^a-z0-9]", "", key.lower())
        if k not in table:
            continue
        original = table[k][1]
        v = plain(original)
        if len(v) > 145 or "{{" in v:
            continue
        if k.startswith("leader") and k[-1:].isdigit():
            typ = plain(table.get(k + "type", ("", ""))[1])
            if norm(label) not in norm(typ):
                continue
        if k == "keypeople" and not ("CEO" in v or "chief executive" in v.lower()):
            continue
        if not any(match(v, a) for a in r["answer"]):
            continue
        return dict(
            title=doc["title"],
            as_of=doc["timestamp"][:10],
            source_url=f"https://en.wikipedia.org/w/index.php?oldid={doc['revision']}",
            text=f"{doc['title']}. {label}: {v}.",
            revision_id=doc["revision"],
            field=table[k][0],
            raw_value=original,
            revision_timestamp=doc["timestamp"],
        )


def run():
    CACHE.mkdir(exist_ok=True, parents=True)
    qa = queryrows()
    sampled = {}
    for spec in catalog():
        i, title, *_ = spec
        groups = defaultdict(list)
        for r in qa[i]:
            groups[tuple(sorted(set(map(norm, r["answer"]))))].append(r)
        if len(groups) < 2:
            continue
        accepted = []
        for dates in groups.values():
            for r in sorted(dates, key=lambda z: z["iso"], reverse=True)[:3]:
                doc = get(title, r["iso"])
                e = inspect_record(spec, r, doc)
                if e:
                    accepted.append((r, e))
                    break
                time.sleep(0.35)
        valid = []
        for (a, da), (b, db) in itertools.combinations(
            sorted(accepted, key=lambda x: x[0]["iso"]), 2
        ):
            if (
                set(map(norm, a["answer"])) & set(map(norm, b["answer"]))
                or da["text"] == db["text"]
                or not da["as_of"] <= a["iso"] < db["as_of"] <= b["iso"]
            ):
                continue
            valid.append(
                dict(
                    id=i,
                    cluster=title,
                    entity=title,
                    question=a["question"],
                    dates=[a["iso"], b["iso"]],
                    answers=[a["answer"][0], b["answer"][0]],
                    aliases=[a["answer"], b["answer"]],
                    docs=[da, db],
                    source="archived field",
                    query_dates=[a["date"], b["date"]],
                )
            )
        if valid:
            sampled[i] = valid[0]
        f = OUT / "upstream/wiki-candidates.json"
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(sampled, indent=2, ensure_ascii=False))
        tmp.replace(f)
        print(
            "screen",
            i,
            title,
            "matches",
            len(valid),
            "running total",
            len(sampled),
            flush=True,
        )
        time.sleep(0.4)


if __name__ == "__main__":
    run()
