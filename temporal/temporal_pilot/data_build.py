"""Verify gold at the requested date against a relation in each real revision."""

from __future__ import annotations
import argparse, html, itertools, json, re
from temporal_pilot.data_fetch import DATA, cache_path, norm, qa, specs

FIELD = {
    "numseasons": "Number of seasons",
    "numepisodes": "Number of episodes",
    "episodes": "Episodes",
    "numberofbooks": "Number of books",
    "incumbent": "Incumbent",
    "chiefjudgename": "Chief justice",
    "latestreleaseversion": "Latest release version",
    "latestrelease": "Latest release",
    "holder": "Current recipient",
    "currentholder": "Current holder",
    "mostrecent": "Most recent recipient",
    "populationmetro": "Metropolitan population",
    "populationtotal": "Total population",
    "populationestimate": "Population estimate",
    "2010popest": "Population estimate",
}
MANUAL_EQUIVALENTS = {
    "Theodore A. Orji": ["Theodore Orji"],
    "Sir Keir Starmer": ["Keir Starmer"],
    "Col. Rajyavardhan Singh Rathore": [
        "Rajyavardhan Singh Rathore",
        "Rajyavardhan Rathore",
    ],
    "Anne Burke": ["Anne M. Burke"],
    "Lloyd Karmeier": ["Lloyd A. Karmeier"],
    "L. E. O. Irabor": ["Lucky Irabor", "Lucky Eluonye Onyenuchea Irabor"],
    "Abayomi Gabriel Olonisakin": ["Abayomi Olonisakin"],
    "Mohammed Sanusi Barkindo": [
        "Mohammad Barkindo",
        "Mohammed Barkindo",
        "Mohammad Sanusi Barkindo",
    ],
    "David Cohen": ["David S. Cohen"],
    "Vishweshwar Hegde Kageri": ["Vishweshwara Hegde Kageri"],
    "K. R. Ramesh Kumar": ["K. R. Ramesh Kumar"],
    "Albert Bryan": ["Albert Bryan Jr."],
    "Phil Rosenfelt": ["Phil Rosenfelt"],
    "Android 10": ["10"],
    "Android 11": ["11"],
}
EXCLUDED_RELATIONS = {
    "Leader of the Opposition (United Kingdom)": "The office holder alone does not show that their party has the second largest Commons membership.",
    "The Big Bang Theory": "Total seasons does not establish the currently airing season, especially after the series finale.",
    "Vikings (TV series)": "Total seasons does not establish the currently airing season during hiatus.",
    "Big Brother 20 (American season)": "The question specifies episodes already aired; a generic infobox episode total may count the announced whole season.",
    "Prime Minister of Papua New Guinea": "An incumbent field alone does not attest who was newly elected.",
}
DENY_AMBIGUOUS_QA = {"Phil Rosenfelt", "130"}


def plain(s):
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"<ref\b[^>]*?(?:/>|>.*?</ref>)", "", s, flags=re.S | re.I)
    for _ in range(4):
        s = re.sub(r"\[\[([^\[\]|]+)(?:\|([^\[\]]+))?\]\]", lambda m: m[2] or m[1], s)
        s = re.sub(r"\{\{(?:nowrap|small|nobold)\|([^{}]+)\}\}", r"\1", s, flags=re.I)
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)
    s = re.sub(r"<[^>]*>", "", s).replace("'''", "").replace("''", "")
    return " ".join(html.unescape(s).split())


def infobox_fields(wiki):
    clean = re.sub(r"<!--.*?-->", "", wiki, flags=re.S)
    m = re.search(r"\{\{\s*infobox[\s_]", clean, re.I)
    if not m:
        return {}
    start = m.start()
    depth = 0
    at = 0
    for match in re.finditer(r"\{\{|\}\}", clean[start:]):
        depth += 1 if match[0] == "{{" else -1
        if not depth:
            at = match.end()
            break
    if not at:
        return {}
    out = {}
    depth = 0
    for line in clean[start : start + at].splitlines():
        m = re.match(r"^\s*\|\s*([^|\[\]{}=]+?)\s*=\s*(.*?)\s*$", line)
        if m and depth == 1:
            out[norm(m[1])] = (m[1].strip(), m[2])
        depth += line.count("{{") - line.count("}}")
    return out


def match_value(raw, aliases):
    text = plain(raw)
    if not text or len(text) > 145 or "{{" in text:
        return False
    for alias in aliases:
        if alias.isdigit():
            if re.match(
                r"^(?:[^(]*?\s)?" + re.escape(alias) + r"(?:\s*\(|\s*<|\s*$)",
                text,
                re.I,
            ):
                return True
            continue
        if norm(text) == norm(alias):
            return True
        if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", text, re.I):
            return True
    return False


def evidence(spec, r):
    i, title, fields = spec
    if title in EXCLUDED_RELATIONS:
        return None, EXCLUDED_RELATIONS[title]
    p = cache_path(title, r["date"])
    if not p.exists():
        return None, "not_fetched"
    doc = json.loads(p.read_text())
    if not doc["id"]:
        return None, "revision_missing"
    aliases = list(dict.fromkeys(r["answer"]))
    if aliases[0] in DENY_AMBIGUOUS_QA:
        return None, "conflicting_gold"
    match_aliases = aliases + sum((MANUAL_EQUIVALENTS.get(a, []) for a in aliases), [])
    table = infobox_fields(doc["text"])
    for field in fields:
        k = norm(field)
        if (
            k == "incumbent"
            and k not in table
            and title == "Governor of the United States Virgin Islands"
        ):
            # Not a name search alone: the last column in the same governors table row must explicitly say Incumbent.
            for tabrow in re.split(r"^\|-.*$", doc["text"], flags=re.M):
                named = [a for a in match_aliases if f"[[{a}]]" in tabrow]
                if named and re.search(r"(?m)^\|[^\n]*\bIncumbent\b[^\n]*$", tabrow):
                    table[k] = ("governor list; term-end = Incumbent", named[0])
                    break
        if k not in table:
            continue
        raw = table[k][1]
        if not match_value(raw, match_aliases):
            continue
        label = FIELD.get(k)
        if label is None:
            if title == "OPEC":
                other = table.get("leadertitle" + k[-1], ("", ""))[1]
                if "secretarygeneral" not in norm(plain(other)):
                    continue
                label = "Secretary General"
            elif title == "Abia State":
                other = table.get(
                    "leadertitle" + k.removeprefix("leadername"), ("", "")
                )[1]
                if norm(plain(other)) not in (
                    "governor",
                    "stategovernor",
                    "governorofabiastate",
                ):
                    continue
                label = "Governor"
            elif (
                title == "Minister of Information and Broadcasting (India)"
                and k == "minister1name"
            ):
                other = table.get("minister1pfo", ("", ""))[1]
                if not (
                    "information" in plain(other).lower()
                    or "independent charge" in plain(other).lower()
                ):
                    continue
                label = "Minister"
            elif title == "Karnataka Legislative Assembly":
                other = table.get("leader1type", ("", ""))[1]
                if "speaker" not in norm(plain(other)):
                    continue
                label = "Speaker"
            else:
                continue
        v = plain(raw)
        version = doc["timestamp"]
        assert version[:10] <= r["date"]
        return {
            "title": doc["title"],
            "as_of": version[:10],
            "revision_timestamp": version,
            "revision_id": doc["id"],
            "source_url": f"https://en.wikipedia.org/w/index.php?oldid={doc['id']}",
            "text": f"{doc['title']}. {label}: {v}.",
            "relation": label,
            "raw_field": table[k][0],
            "raw_value": raw.strip(),
            "kind": "archived Wikipedia infobox field",
        }, "match"
    return None, "no_explicit_matching_relation"


def build():
    byid = qa()
    out = []
    log = {}
    for spec in specs():
        i, title, _ = spec
        candidates = []
        audit = []
        for r in byid[i]:
            d, why = evidence(spec, r)
            audit.append((r["date"], r["answer"], why))
            if d:
                candidates.append((r, d))
        ordered = sorted(candidates, key=lambda pair: pair[0]["date"])
        possible = []
        for (a, da), (b, db) in itertools.combinations(ordered, 2):
            aa = set(map(norm, a["answer"]))
            ab = set(map(norm, b["answer"]))
            if (
                aa & ab
                or da["revision_id"] == db["revision_id"]
                or not (da["as_of"] <= a["date"] < db["as_of"] <= b["date"])
            ):
                continue
            if da["relation"] != db["relation"]:
                continue
            possible.append((a, da, b, db))
        log[title] = audit
        if not possible:
            continue
        a, da, b, db = possible[0]
        assert norm(a["answer"][0]) != norm(b["answer"][0])
        out.append(
            dict(
                id=i,
                cluster="enwiki:" + title,
                question=a["question"],
                dates=[a["date"], b["date"]],
                answers=[a["answer"][0], b["answer"][0]],
                aliases=[
                    list(dict.fromkeys(a["answer"])),
                    list(dict.fromkeys(b["answer"])),
                ],
                docs=[da, db],
                date_precision=["day", "day"],
                source="SituatedQA dev + historical English Wikipedia",
                validation="matched field and entity in both archived revisions",
            )
        )
    return out, log


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    out, log = build()
    for r in out:
        print(r["question"], r["answers"], [d["text"] for d in r["docs"]])
    print(len(out), "explicitly supported date pairs")
    (DATA / "wiki-pairs.work.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    )
    (DATA / "wiki-screen.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False) + "\n"
    )
    if args.freeze:
        (DATA / "wiki-pairs.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False) + "\n"
        )
