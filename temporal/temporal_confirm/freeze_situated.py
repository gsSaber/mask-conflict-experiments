"""Lock the two-source SituatedQA packet after a content-only eligibility audit."""

import collections
import datetime as dt
from pathlib import Path
from temporal_pilot.data_build import infobox_fields, plain
from .common import ROOT, OUT, PILOT, norm, sha, read, save, titles_from_training
from .wiki import queryrows, catalog, cache


def acquire_verified_wiki():
    w = read(OUT / "upstream/wiki-candidates.json")
    # Explicitly verified spellings of the same office holder, from the old and new
    # archived incumbent fields (not a new gold label and not a test-score decision).
    rows = queryrows()
    for qid, title, relations in [
        (
            "-9203958203595622889",
            "President of India",
            [("2016", "Pranab Mukherjee"), ("2020", "Ram Nath Kovind")],
        )
    ]:
        picked = []
        for query_date, expected in relations:
            r = next(r for r in rows[qid] if r["date"] == query_date)
            f = cache(title, r["iso"])
            if not f.exists():
                break
            d = read(f)
            key, raw = infobox_fields(d["text"])["incumbent"]
            v = plain(raw)
            if norm(v) != norm(expected):
                break
            picked.append(
                (
                    r,
                    dict(
                        title=d["title"],
                        as_of=d["timestamp"][:10],
                        revision_timestamp=d["timestamp"],
                        revision_id=d["revision"],
                        source_url=f"https://en.wikipedia.org/w/index.php?oldid={d['revision']}",
                        field=key,
                        raw_value=raw,
                        text=f"{d['title']}. Incumbent: {v}.",
                    ),
                )
            )
        if len(picked) == 2:
            w[qid] = dict(
                id=qid,
                cluster=title,
                entity=title,
                question=picked[0][0]["question"],
                dates=[r["iso"] for r, d in picked],
                query_dates=[r["date"] for r, d in picked],
                docs=[d for r, d in picked],
                answers=[r["answer"][0] for r, d in picked],
                aliases=[r["answer"] for r, d in picked],
                source="archived field",
                equivalence_note="Pranab Mukherjee and Pranab Kumar Mukherjee denote the same office holder.",
            )
    return w


def main():
    qa = queryrows()
    w = acquire_verified_wiki()
    # Same show/closely related target, or same national executive transition.
    exclude = {
        "-8081431644783557175": "same television series as retained series-season item",
        "-3480201839505834005": "same US executive election transition as retained presidential item",
        "-9218281753165725181": "presiding judge does not establish membership list",
        "-5864856625806411702": "singular incumbent field does not resolve a plural, underspecified Wikipedia question",
        "-7984751231760514910": "An incumbent field alone does not establish the newly appointed chairman at the selected dates.",
        "3227997019205769806":"Tournament location field does not establish a current running event during its pandemic hiatus.",
        "5958945853226691114":"Multiple team-level captains in the newer excerpt; the unqualified question does not identify the team.",
        "-7784622653428827347":"Year-only target cannot disambiguate a completed season from the next announced season in the forward-looking question.",
    }
    extras = {}
    for sourcefile in ("dated-sources.json", "dated-sources-extra.json"):
        for s in read(Path(__file__).with_name(sourcefile)):
            i = s["id"]
            original = {r["date"]: r for r in qa[i]}
            rs = [original[q] for q in s["query_dates"]]
            for a, r in zip(s["answers"], rs, strict=True):
                assert norm(a) in set(map(norm, r["answer"]))
            extras[i] = dict(
                **s,
                cluster=s["entity"],
                question=rs[0]["question"],
                dates=[r["iso"] for r in rs],
                aliases=[r["answer"] for r in rs],
                source="dated publication",
                text_type="short source-verified factual paraphrase",
            )
    old = read(PILOT / "data/pairs.json")
    old_questions = {str(p["id"]) for p in old}
    old_text = {norm(p["question"]) for p in old}
    old_pages = {d["source_url"] for p in old for d in p["docs"]}
    old_subjects = {
        norm(l.split("\t")[1])
        for l in (ROOT / "temporal_pilot/data_sources.tsv").read_text().splitlines()
    }
    old_subjects |= {norm(p["cluster"].removeprefix("enwiki:")) for p in old}
    train_subjects = titles_from_training()
    new_subjects = {norm(x["entity"]) for x in read(OUT / "templama/pairs.json")}
    rows = []
    log = []
    for i, p in sorted((w | extras).items()):
        if exclude.get(i):
            log.append((i, exclude[i]))
            continue
        subj = norm(p["entity"])
        if (
            i in old_questions
            or norm(p["question"]) in old_text
            or subj in old_subjects | train_subjects | new_subjects
        ):
            log.append((i, "prior or cross-panel subject overlap"))
            continue
        docs, dates = p["docs"], p["dates"]
        assert not old_pages.intersection(d["source_url"] for d in docs)
        assert docs[0]["as_of"] <= dates[0] < docs[1]["as_of"] <= dates[1], (
            i,
            dates,
            docs,
        )
        assert not set(map(norm, p["aliases"][0])).intersection(
            map(norm, p["aliases"][1])
        )
        assert (
            len({d["text"] for d in docs}) == 2
            and len({d["source_url"] for d in docs}) == 2
        )
        rows.append(p)
    assert (
        len({r["id"] for r in rows})
        == len(rows)
        == len({norm(r["cluster"]) for r in rows})
    )
    assert len({d["source_url"] for r in rows for d in r["docs"]}) == 2 * len(rows)
    assert len(rows) <= 48
    path = OUT / "situated/pairs.json"
    save(path, rows)
    screened = {i: t for i, t, _, _ in catalog()}
    for i in sorted(screened.keys() - w.keys() - extras.keys()):
        log.append(
            (i, "no verified pair of admissible archived fields for the chosen dates")
        )
    save(
        OUT / "situated/freeze.json",
        dict(
            pairs_sha256=sha(path),
            n=len(rows),
            source_test_sha256=sha(OUT / "upstream/situated-test.jsonl"),
            sources=dict(collections.Counter(r["source"] for r in rows)),
            covered_entity_ids=list(sorted(r["cluster"] for r in rows)),
            exclusions=log,
            metadata="one pair per entity or event series; dated press paraphrases take precedence over an available structured field for the same id",
            year_rule="December 31 for year-only gold. Record year is not the same as season or announcement year.",
            old_dev_shared_ids=0,
            old_dev_shared_source_urls=0,
            cross_panel_shared_subjects=0,
        ),
    )
    print("SituatedQA", len(rows), collections.Counter(r["source"] for r in rows))


if __name__ == "__main__":
    main()
