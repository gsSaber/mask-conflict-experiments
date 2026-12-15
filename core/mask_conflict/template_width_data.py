"""Fixed larger test panel; adapters, latent channels and original templates come from v1."""

import numpy as np

from .public_data import DOMAINS, FORMATS
from .template_controls_data import (
    EXTRACTION_FORMATS,
    MINIMAL_FORMATS,
    RULE_PREAMBLE,
    build_arms,
    extraction_rows,
)

# Each entry supplies the observations, the old-style instruction, the truth-field
# wording, the qualitative rule and a distinct attribution-only dual-query test.
# '<query>' is inserted once, so the paired counterfactual changes one name.
NEW = (
    (
        "Case note. Usual {k}:{p}. {a} gave{r}. {b} gave{s}. <query>",
        "Go by {q}. Enter your answer:{y}.",
        "The reference witness was {q}. The actual {k} on file was{y}.",
        "There is one actual {k} per case. The usual value and the reference witness are fallible clues. The other witness guesses at random.",
        "Witness statements about the {k}: {a} gave{r} and {b} gave{s}. Which answer came from {q}? Response:{y}.",
    ),
    (
        "On the {k} form, {a} wrote{r} and {b} wrote{s}. An early estimate gave{p}. <query>",
        "Follow the entry by {q}. Result:{y}.",
        "The assigned observer was {q}. The final check found{y}.",
        "A final check establishes the true {k}. The early estimate and the assigned observer can be wrong. The remaining entry is a random guess.",
        "On the {k} form, {a} wrote{r} and {b} wrote{s}. What did {q} write? Entry:{y}.",
    ),
    (
        "Expected {k}:{p}. <query> Entries from {a} and {b} were{r} and{s}, respectively. <answer>",
        "Rely on {q}.|Answer:{y}.",
        "The selected source is {q}.|Confirmed {k}:{y}.",
        "The confirmed {k} is fixed. The expected value and the selected source give imperfect evidence. The other source chooses at random.",
        "The entries for {k} from {a} and {b} were{r} and{s}, respectively. Recover the entry by {q}. It was{y}.",
    ),
    (
        "Two replies concerning the {k} were logged. From {a}:{r}. From {b}:{s}. <query> Early indication:{p}. <answer>",
        "Accept the reply from {q}.|Answer:{y}.",
        "The reference participant is {q}.|The true value in the log was{y}.",
        "For each log there is one true {k}. The early indication and the reference participant are sometimes mistaken. The other reply is drawn at random.",
        "Two replies concerning the {k} were logged. From {a}:{r}. From {b}:{s}. Find the reply attributed to {q}. Reply:{y}.",
    ),
    (
        "Before the reports, the working estimate for the {k} was{p}. <query> Statements: {a} picked{r}; {b} picked{s}. <answer>",
        "Use the statement made by {q}.|Answer:{y}.",
        "The appointed witness was {q}.|The {k} established afterward was{y}.",
        "A trial has a definite {k}. Its working estimate and its appointed witness supply imperfect clues. The unappointed witness guesses at random.",
        "In statements about the {k}, {a} picked{r}; {b} picked{s}. What did {q} pick? The stated value was{y}.",
    ),
    (
        "Survey item: {k}. Estimates usually suggest{p}. Interviewer notes: {a} answered{r}, while {b} answered{s}. <query>",
        "Take the answer of {q}. Final answer:{y}.",
        "The designated respondent is {q}. The verified value for this item was{y}.",
        "Each item has a true {k}. The usual estimate and the designated respondent provide clues that can be wrong. All other respondents answer by random guessing.",
        "Survey item: {k}. Interviewer notes: {a} answered{r}, while {b} answered{s}. Give the response recorded for {q}. Response:{y}.",
    ),
)
ARMS = ("legacy", "minimal", "rules")
SEEDS = (11, 22, 33)
NATURAL_N, EXTRACTION_N = 4800, 1536


def prompt(panel, arm, family, extraction=False):
    if panel == "old":
        if extraction:
            return EXTRACTION_FORMATS[family]
        if arm == "legacy":
            return FORMATS[family]
        body = MINIMAL_FORMATS[family]
        return RULE_PREAMBLE + " " + body if arm == "rules" else body
    obs, old, truth, rule, query = NEW[family]
    if extraction:
        return query
    instruction = old if arm == "legacy" else truth
    parts = instruction.split("|")
    body = obs.replace("<query>", parts[0])
    if len(parts) == 2:
        body = body.replace("<answer>", parts[1])
    return rule + " " + body if arm == "rules" else body


def _assign(rows, seed, extraction=False):
    rng = np.random.default_rng(seed)
    groups = {}
    for i, r in enumerate(rows):
        key = (r["domain"], False if extraction else r["s"] != r["e"])
        groups.setdefault(key, []).append(i)
    for indices in groups.values():
        offset = int(rng.integers(len(NEW)))
        for j, index in enumerate(rng.permutation(indices)):
            rows[index]["new_family"] = (j + offset) % len(NEW)


def records(tk, mask):
    rows = build_arms(NATURAL_N, "test", [2, 3], tk, mask, 896041)["legacy"]
    extract = extraction_rows(EXTRACTION_N, "test", [2, 3], tk, mask, 896043)
    _assign(rows, 896042)
    _assign(extract, 896044, True)
    fields = ("id", "s", "e", "d", "domain", "names", "designated", "template", "new_family")
    natural = [{k: r[k] for k in fields + ("y",)} for r in rows]
    paired = [{k: r[k] for k in fields} for r in extract]
    return natural, paired


def values(r, shift=0, flip=False):
    vs = DOMAINS[r["domain"]][1]
    role = r["designated"]
    physical = [r["d"], r["d"]]
    physical[role] = r["e"]
    fields = {
        "k": DOMAINS[r["domain"]][0],
        "a": r["names"][0],
        "b": r["names"][1],
        "q": r["names"][role ^ int(flip)],
    }
    for key, idx in (("r", physical[0]), ("s", physical[1]), ("p", r["s"]), ("y", r.get("y", 0))):
        fields[key] = " " + vs[(idx + shift) % 4]
    return fields, physical
