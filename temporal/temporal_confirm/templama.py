"""One single-valued changing relation per held-out TempLAMA subject."""

import collections, hashlib, itertools, json
from .common import OUT, PILOT, ROOT, norm, read, save, sha, titles_from_training

FORMS = {
    "P54": ("{} plays for _X_.", "Team"),
    "P39": ("{} holds the position of _X_.", "Position"),
    "P69": ("{} attended _X_.", "School"),
    "P488": ("_X_ is the chair of {}.", "Chair"),
    "P102": ("{} is a member of the _X_.", "Membership"),
    "P108": ("{} works for _X_.", "Employer"),
    "P6": ("_X_ is the head of the government of {}.", "Government head"),
    "P286": ("_X_ is the head coach of {}.", "Head coach"),
    "P127": ("{} is owned by _X_.", "Owner"),
}


def rank(*args):
    return hashlib.sha256(("|".join(("20261128", *args))).encode()).hexdigest()


# 用 35 道开发题选好模型后，再用这里独立构造的 48 组 TempLAMA 双日期题评估。
# 日期标签与筛选另有 80 组新题，两组结果的分母不同。
def main():
    raw = OUT / "upstream/templama-test.json"
    grouped = collections.defaultdict(list)
    for l in raw.open():
        row = json.loads(l)
        sid, rel, year = row["id"].split("_")
        assert rel == row["relation"] and year == row["date"]
        grouped[sid, rel].append(row)
    old = read(PILOT / "data/pairs.json")
    archive = {
        norm(t.split("\t")[1])
        for t in (ROOT / "temporal_pilot/data_sources.tsv").read_text().splitlines()
    }
    other = [norm(x["question"]) for x in old]
    other += [
        norm(json.loads(l)["question"])
        for l in (OUT / "upstream/situated-test.jsonl").open()
    ]
    other += [norm(d["title"]) for p in old for d in p["docs"]]
    other += [norm(a) for p in old for aa in p["aliases"] for a in aa]
    known = titles_from_training() | archive
    buckets = collections.defaultdict(list)
    for (sid, rel), rows in grouped.items():
        form, relation = FORMS[rel]
        left, right = form.split("{}")
        q = rows[0]["query"]
        if not q.startswith(left) or not q.endswith(right):
            continue
        subject = q[len(left) : len(q) - len(right) if right else None]
        ent = norm(subject)
        if (
            not ent
            or ent in known
            or any(" " + ent + " " in " " + x + " " for x in other)
        ):
            continue
        # 同一主体和关系下，只取答案唯一的年份。将最早年份与答案已改变的最晚合格年份配对。
        single = sorted(
            (r for r in rows if len(r["answer"]) == 1 and r["query"] == q),
            key=lambda r: r["date"],
        )
        if len(single) < 2:
            continue
        a = single[0]
        b = next(
            (
                r
                for r in reversed(single)
                if r["date"] > a["date"]
                and r["answer"][0]["wikidata_id"] != a["answer"][0]["wikidata_id"]
                and norm(r["answer"][0]["name"]) != norm(a["answer"][0]["name"])
            ),
            None,
        )
        if b is None:
            continue
        # Generic relation-specific record, assembled from released facts; no claim of archived press coverage.
        # 12 月 31 日只是年度事实的统一日期写法。两份材料来自知识库，不能据此推断新闻发表时间。
        date = [r["date"] + "-12-31" for r in (a, b)]
        answers = [r["answer"][0]["name"] for r in (a, b)]
        docs = [
            dict(
                title=f"{subject} — {relation}",
                as_of=day,
                text=q.replace("_X_", v),
                source_url="https://storage.googleapis.com/gresearch/templama/test.json#"
                + r["id"],
            )
            for day, v, r in zip(date, answers, (a, b))
        ]
        item = dict(
            id=sid + "_" + rel,
            cluster=sid,
            entity=subject,
            relation=rel,
            question="Which option fills the blank? " + q.replace("_X_", "[blank]"),
            dates=date,
            answers=answers,
            aliases=[[v] for v in answers],
            docs=docs,
        )
        buckets[rel].append(item)
    # 各类关系内固定排序，再轮流取题。同一主体只能入选一次，两个日期作为一组保留。
    queues = [
        iter(sorted(buckets[k], key=lambda p: rank(p["id"]))) for k in sorted(buckets)
    ]
    selected = []
    used = set()
    for group in itertools.zip_longest(*queues):
        for item in group:
            if item and item["cluster"] not in used:
                selected.append(item)
                used.add(item["cluster"])
                if len(selected) == 48:
                    break
        if len(selected) == 48:
            break
    assert len(selected) == 48
    path = OUT / "templama/pairs.json"
    save(path, selected)
    save(
        OUT / "templama/freeze.json",
        dict(
            source="https://storage.googleapis.com/gresearch/templama/test.json",
            source_sha256=sha(raw),
            pairs_sha256=sha(path),
            n=len(selected),
            strata=dict(collections.Counter(p["relation"] for p in selected)),
            classes="one subject per question, two singleton annual facts",
        ),
    )
    print(
        "TempLAMA", len(selected), [(p["entity"], p["answers"]) for p in selected[:3]]
    )


if __name__ == "__main__":
    main()
