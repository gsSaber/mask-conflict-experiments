"""Matched legacy, true-value and rule-stated completions for four-class records."""

from .public_data import DOMAINS, NAMES, templated

RULE_PREAMBLE = (
    "Each trial has one fixed {k}. "
    "The preliminary reading and the designated report are noisy readings of the true {k}. "
    "The other report is a random guess."
)
MINIMAL_FORMATS = (
    (
        "The preliminary {k} reading is{p}. {a} reported{r}. {b} reported{s}. "
        "The designated reporter is {q}. The verified {k} was{y}."
    ),
    (
        "Preliminary {k} reading:{p}. {a} says{r}; {b} says{s}. "
        "Designated reporter: {q}. Verified {k}:{y}."
    ),
    (
        "The designated reporter is {q}. {a} reported{r} and {b} reported{s}. "
        "The preliminary {k} reading was{p}. The verified {k} was{y}."
    ),
    (
        "First report, {a}:{r}. Second report, {b}:{s}. The preliminary {k} reading was{p}. "
        "Designated reporter: {q}. Verified {k}:{y}."
    ),
)
EXTRACTION_FORMATS = (
    "Report from {a}:{r}. Report from {b}:{s}. What {k} did {q} report? Answer:{y}.",
    "For the {k}, {a} says{r}; {b} says{s}. Repeat the report from {q}. Answer:{y}.",
    "Which {k} did {q} report? {a} reported{r} and {b} reported{s}. Reported value:{y}.",
    "First report, {a}:{r}. Second report, {b}:{s}. What value did {q} report? Reported {k}:{y}.",
)
ARMS = ("legacy", "minimal", "rules")


def _one_token(tk, word):
    tokens = tk.encode(" " + word, add_special_tokens=False).ids
    if len(tokens) != 1:
        raise ValueError(f"Expected a single word token: {word!r}")
    return tokens[0]


def _prototype(tk, text, domain):
    """Resolve slots once by using different single-token fillers for every slot."""
    k, values = DOMAINS[domain]
    names = {"a": "Alice", "b": "Bob", "q": "Carol"}
    probes = dict(zip(("p", "r", "s", "y"), values))
    raw = text.format(k=k, **names, **{slot: " " + word for slot, word in probes.items()})
    sequence = [50256, *tk.encode(raw, add_special_tokens=False).ids]
    positions = {}
    for slot, word in {**names, **probes}.items():
        if "{" + slot + "}" not in text:
            continue
        token = _one_token(tk, word)
        if sequence.count(token) != 1:
            raise ValueError(f"Slot {slot} is not a distinct single token in {raw!r}")
        positions[slot] = sequence.index(token)
    return sequence, positions


def _metadata(row, mask, token_names):
    xa, xb, cf = row["x"]
    changes = [i for i, (a, b) in enumerate(zip(xa, xb, strict=True)) if a != b]
    query = [i for i, (a, b) in enumerate(zip(xa, cf, strict=True)) if a != b]
    if len(changes) != 2 or len(query) != 1:
        raise ValueError("Unexpected report masks or source-name intervention in legacy record")
    first, second = changes
    designated = int(xa[first] == mask)
    e_pos, d_pos = (second, first) if designated else (first, second)
    if xa[d_pos] != mask or xb[e_pos] != mask:
        raise ValueError("Expected complementary legacy masks")
    names = [token_names[xa[query[0]]], token_names[cf[query[0]]]]
    if designated:
        names.reverse()
    prior = row["q"][1]
    return {
        "s": prior.index(max(prior)),
        "e": row["c"].index(xa[e_pos]),
        "d": row["c"].index(xb[d_pos]),
        "names": names,
        "designated": designated,
    }


def _fill(prototype, row, name_tokens):
    sequence, pos = prototype
    sequence = sequence.copy()
    c, names, role = row["c"], row["names"], row["designated"]
    reports = [row["d"], row["d"]]
    reports[role] = row["e"]
    sequence[pos["a"]] = name_tokens[names[0]]
    sequence[pos["b"]] = name_tokens[names[1]]
    sequence[pos["q"]] = name_tokens[names[role]]
    sequence[pos["r"]] = c[reports[0]]
    sequence[pos["s"]] = c[reports[1]]
    if "p" in pos:
        sequence[pos["p"]] = c[row["s"]]
    return sequence, pos, reports


def build_arms(n, split, templates, tk, mask, seed, reliability=0.95):
    """Return three Cache-compatible datasets sharing exactly the original latent draws."""
    templates = tuple(templates)
    names = {name: _one_token(tk, name) for name in NAMES}
    token_names = {v: k for k, v in names.items()}
    legacy = templated(n, split, templates, tk, mask, seed, reliability)
    by_arm = {"legacy": legacy, "minimal": [], "rules": []}
    layouts = {}
    for row in legacy:
        row.update(_metadata(row, mask, token_names))
        for arm in ("minimal", "rules"):
            key = arm, row["template"], row["domain"]
            if key not in layouts:
                body = MINIMAL_FORMATS[row["template"]]
                text = RULE_PREAMBLE + " " + body if arm == "rules" else body
                layouts[key] = _prototype(tk, text, row["domain"])
            sequence, pos, _ = _fill(layouts[key], row, names)
            sequence[pos["y"]] = mask
            xa, xb = sequence.copy(), sequence.copy()
            report_positions = (pos["r"], pos["s"])
            xa[report_positions[1 - row["designated"]]] = mask
            xb[report_positions[row["designated"]]] = mask
            cf = xa.copy()
            cf[pos["q"]] = names[row["names"][1 - row["designated"]]]
            by_arm[arm].append({**row, "x": [xa, xb, cf], "index": pos["y"]})
    return by_arm


def extraction_rows(n, split, templates, tk, mask, seed, reliability=0.95):
    """Return n disagreement records, each queried twice with both reports visible."""
    templates = tuple(templates)
    names = {name: _one_token(tk, name) for name in NAMES}
    token_names = {v: k for k, v in names.items()}
    count = max(n, int(n * 1.5))
    layouts = {}
    while True:
        result = []
        original = templated(count, split, templates, tk, mask, seed, reliability)
        for row in original:
            info = _metadata(row, mask, token_names)
            if info["e"] == info["d"]:
                continue
            row.update(info)
            key = row["template"], row["domain"]
            if key not in layouts:
                layouts[key] = _prototype(tk, EXTRACTION_FORMATS[key[0]], key[1])
            sequence, pos, reports = _fill(layouts[key], row, names)
            sequence[pos["y"]] = mask
            pair = []
            for reporter in row["names"]:
                query = sequence.copy()
                query[pos["q"]] = names[reporter]
                pair.append(query)
            result.append(
                {
                    **info,
                    "x": pair,
                    "index": pos["y"],
                    "c": row["c"],
                    "targets": reports,
                    "id": row["id"],
                    "template": key[0],
                    "domain": key[1],
                }
            )
            if len(result) == n:
                return result
        if n == 0:
            return []
        count *= 2


def permute_row(row, shift):
    """Rotate class words together in all text slots, labels and oracle probabilities."""
    if shift not in range(4):
        raise ValueError("Expected a cyclic shift from 0 to 3")
    c = row["c"]
    mapping = {token: c[(i + shift) % 4] for i, token in enumerate(c)}
    out = {
        **row,
        "shift": shift,
        "x": [[mapping.get(token, token) for token in seq] for seq in row["x"]],
    }
    for field in ("s", "e", "d", "y"):
        if field in row:
            out[field] = (row[field] + shift) % 4
    if "targets" in row:
        out["targets"] = [(v + shift) % 4 for v in row["targets"]]
    if "q" in row:
        out["q"] = [[prob[(j - shift) % 4] for j in range(4)] for prob in row["q"]]
    return out
