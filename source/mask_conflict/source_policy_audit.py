"""Re-read each rendered record and question to verify its gold without generator state."""

import json
import re

from .mixture_prediction import atomic_save
from .source_policy_data import OUT, examples


def audit():
    splits = json.loads((OUT / "data.json").read_text())
    result = {}
    for split, rows in splits.items():
        n = 0
        first_score = []
        for row in rows:
            first_predictions = []
            labels = []
            for prompt, label in examples(row, split):
                *passages, question, answer = prompt.splitlines()
                assert answer == "Answer:"
                alias = re.search(r"\brecord ([A-Z])\b", question, re.I)[1]
                year = re.search(r"\b\d{4}\b", question)[0]
                documents = {}
                for line in passages:
                    tagged = re.fullmatch(r"Record ([A-Z]): (.+)", line)
                    dates = [
                        part
                        for part in re.findall(r"\(([^()]*)\)", tagged[2])
                        if part.lower().startswith("born ")
                    ]
                    assert len(dates) == 1
                    numbers = re.findall(r"\b\d{4}\b", dates[0])
                    assert len(numbers) == 1 and not re.search(
                        r"\bdied\b", dates[0], re.I
                    )
                    documents[tagged[1]] = numbers[0]
                assert (documents[alias] == year) == label
                first_predictions.append(next(iter(documents.values())) == year)
                labels.append(label)
                n += 1
            if split == "test" and not row["agree"]:
                first_score.extend(
                    first_predictions[i] == labels[i]
                    and first_predictions[i + 2] == labels[i + 2]
                    for i in (0, 1)
                )
        result[split] = {"questions_verified": n}
        if first_score:
            result[split]["first_excerpt_only_pair_accuracy"] = sum(first_score) / len(
                first_score
            )
    atomic_save(OUT / "rendered-label-audit.json", result)
    print(result)


if __name__ == "__main__":
    audit()
