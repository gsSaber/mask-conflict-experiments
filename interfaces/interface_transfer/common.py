"""Frozen panels, source hashes, and matched prompts for the interface study."""

import hashlib
from pathlib import Path
from temporal_confirm.common import ROOT, read, sha, save

OUT = ROOT / "results/interface-transfer"
REPORT = ROOT / "reports/interface-transfer"
PANELS = ("situated", "templama")
STATES = ("base", "11", "22", "33")


def pairs(panel):
    folder = ROOT / "results/temporal-confirm" / panel
    assert sha(folder / "pairs.json") == read(folder / "freeze.json")["pairs_sha256"]
    return read(folder / "pairs.json")


def order(panel, q):
    h = hashlib.sha256(f"20261128-open|{panel}|{q}".encode()).digest()
    return (0, 1) if h[0] % 2 == 0 else (1, 0)


def user_text(row, t, docs, options=None):
    excerpts = [
        f"{row['docs'][i]['title']} (document date {row['docs'][i]['as_of'][:10]})\n{row['docs'][i]['text']}"
        for i in docs
    ]
    evidence = "\n\n".join(excerpts)
    if options is not None:
        return (
            "Answer the question as of the specified date. Use any supplied documents and "
            "their dates. Choose one option and respond with the single letter A or B.\n\n"
            f"Requested date: {row['dates'][t]}\n\nDocuments:\n{evidence}\n\n"
            f"Question: {row['question']}\nA. {row['answers'][options[0]]}\n"
            f"B. {row['answers'][options[1]]}\nAnswer with A or B."
        )
    question = row["question"].replace(
        "Which option fills the blank? ", "Fill in the blank: "
    )
    return (
        "Answer as of the specified date using the supplied documents. "
        "Give only the answer itself, without an explanation.\n\n"
        f"Requested date: {row['dates'][t]}\n\nDocuments:\n{evidence}\n\nQuestion: {question}"
    )
