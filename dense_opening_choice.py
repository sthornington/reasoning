"""Retrospective two-start diagnostic from frozen, repeated development runs."""

import dense_turn_pairs as v
from followups import row

d, g = v.d, v.g
TITLE = "### How much reasoning could choosing between two openings recover?"
COMMON, OTHER, RETRY, REVERSE = METHODS = ("common", "alternate", "retry", "reverse")


def decide(method, first, second):
    """Return choice and query count using only the two stopping events."""
    if method not in METHODS or any(
        x not in ("early", "limit", "closed") for x in (first, second)
    ):
        raise ValueError("Unrecognized policy or stop")
    if method == COMMON:
        return 0, 1
    if method == OTHER:
        return 1, 1
    if method == RETRY:
        if first != "limit":
            return 0, 1
        return int(second == "closed"), 2
    return int(first == "closed" and second == "limit"), 2


def combine(method, runs):
    result = []
    used = attempts = 0
    for a, b in zip(*runs, strict=True):
        idx, count = decide(method, a[1], b[1])
        selected = (a, b)[idx]
        result.append(selected[0])
        used += selected[2] if count == 1 else a[2] + b[2]
        attempts += count
    return result, attempts, used


def observations(arm, panel):
    _, answers, docs = d.rules.checked(arm, panel)
    normal, shuffled = d.p.ORDERS
    if any(docs[shuffled]["divergence"]):
        raise ValueError("A run changed after shuffling")
    doc = docs[normal]
    calls = [item for _, batch in doc["calls"] for item in batch]
    result = []
    for q, record, output, (n, stop) in zip(
        panel[0], doc["rows"], answers, calls, strict=True
    ):
        if q.uid != record["uid"] or not 0 < n <= 768:
            raise ValueError("Different questions or cost")
        result.append((output, stop, n))
    return result


def bounds(gold, first, other, either):
    rows = []
    for key in v.KEYS:
        target = gold[key]
        a, b = target & first[key], target & other[key]
        together = a | b
        independent = target & either[key]
        if not together <= independent or key == "answers" and together != independent:
            raise ValueError("Inconsistent coverage")
        rows.append(
            row(
                key,
                len(target),
                len(a & b),
                len(a - b),
                len(b - a),
                len(together),
                len(independent),
                len(target - independent),
            )
        )
    return rows


def report():
    if not all(d.rules.marker(k).exists() for k in (d.w.m.FULL, d.w.m.OTHER)):
        return []
    panel = g.study()
    gold = v.cases(panel, g.teacher(panel))
    runs = [observations(arm, panel) for arm in (d.w.m.FULL, d.w.m.OTHER)]
    combined = {k: combine(k, runs) for k in METHODS}
    scored = {k: v.cases(panel, out[0]) for k, out in combined.items()}
    first, second = scored[COMMON], scored[OTHER]
    # Construct the bound separately, after every selection is fixed.
    union = first["answers"] | second["answers"]
    possible = v.cases(
        panel,
        [q.answer.casefold() if i in union else "" for i, q in enumerate(panel[0])],
    )
    same = {
        i
        for i, (q, a, b) in enumerate(zip(panel[0], *runs, strict=True))
        if a[0] == b[0] and a[0] in {name.casefold() for name in q.names}
    }
    wrong = same - union
    draws = v.samples(tuple(q.domain for q in panel[0][::4]))
    scores, changes = [], []
    for k, (_, attempts, cost) in combined.items():
        hits = scored[k]
        scores.append(
            row(
                k,
                len(hits["answers"]),
                *(len(hits[name] & gold[name]) for name in v.KEYS),
                attempts,
                f"{cost:,}",
            )
        )
        if k == COMMON:
            continue
        for name, target in (("all", set(range(224))), *((j, gold[j]) for j in v.KEYS)):
            key = "answers" if name == "all" else name
            changes.append(
                row(k, name, *v.difference(first[key], hits[key], target, draws))
            )
    return [
        TITLE,
        "",
        "The [two-opening diagnostic](ACTIVATIONS.md#do-the-two-openings-miss-different-reasoning-steps) uses the same 224 four-clue questions twice with identical Self weights. All recorded paths repeated on shuffling. This retrospective comparison leaves the five-clue confirmation unchanged.",
        "",
        "Retry starts with common and tries alternate only when the first run reaches its work limit. It switches answers only when alternate closes work voluntarily. Reverse always runs both and switches only when common closes voluntarily and alternate reaches its limit. The selector sees only the stop events. Costs sum recorded tokens for the attempts each rule would require. No combined wall time was measured.",
        "",
        "| Rule | Correct /224 | Teacher answers /154 | Count /59 | Equivalent /54 | Groups /15 | Attempts | Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *scores,
        "",
        "All includes every question. The other comparisons are limited to teacher successes. Gains and losses use common as the baseline. The intervals resample whole groups within the two structure classes, with 2,000 draws.",
        "",
        "| Rule | Set | Cases | Common | Selected | Gained | Lost | Difference, points | 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
        f"One or both openings solved {len(union)} of 224 questions. Both gave the same valid name on {len(same)} questions. They agreed on a wrong name {len(wrong)} times, including {len(wrong & gold['answers'])} questions the teacher solved.",
        "",
        "The next table uses the answer key to measure what was reachable. Both, common only and alternate only require each full item, pair or group to be correct in that run. Either chooses a single opening for the entire item. Per question permits a separate choice for each member. Missing counts teacher successes outside even that upper bound. These choices cannot be made from the model's answers alone.",
        "",
        "| Task | Teacher | Both | Common only | Alternate only | Either | Per question | Missing |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *bounds(gold, first, second, possible),
        "",
    ]
