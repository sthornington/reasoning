"""Audit held-out tool decisions under opposite instructions at fixed evidence."""

from collections import Counter

import rule_anchor_errors as errors
from followups import row
from width_study import read

e, g = errors.e, errors.g
STAGES = ("minimal", "detour", "missing", "unfinished", "judgment", "citation")
FIELDS = ("All searches", "All readings")


def outcome(question, actions, directory, catalog, limit):
    grade = e.score(question, actions, catalog, limit, directory)
    kind, key, _ = actions[-1]
    if grade["minimal"]:
        stage = "minimal"
    elif grade["correct"]:
        stage = "detour"
    elif not grade["sufficient"]:
        stage = "missing"
    elif kind != "answer":
        stage = "unfinished"
    elif key.split()[0] != e.target(question, catalog):
        stage = "judgment"
    else:
        stage = "citation"
    return stage, grade["cut"], actions[0][0] == "cutoff", kind == "invalid"


def audit(doc, panels, limit, expected, *, cutoffs=None):
    totals = {k: Counter() for k in FIELDS}
    strict = {k: set() for k in FIELDS}
    complete = {k: set() for k in FIELDS}
    seen = {}
    for label, suffix, (questions, book, cat) in zip(
        ("first", "second"), ("A", "B"), panels, strict=True
    ):
        for q, rec in zip(questions, doc[label]["rows"], strict=True):
            reading = q["need"] == "read"
            field = FIELDS[int(reading)]
            part = ("Read " if reading else "Search ") + suffix
            uid = q["name"], q["condition"], q["above"]
            key = part, uid
            if rec["uid"] != q["uid"] or key in seen or type(q["above"]) is not bool:
                raise ValueError("Mismatched catalog decision")
            stage, cutoff, early, invalid = outcome(q, rec["actions"], book, cat, limit)
            counts = totals[field]
            counts[stage] += 1
            counts["cutoff"] += int(cutoff)
            counts["early"] += int(early)
            counts["invalid"] += int(invalid)
            if cutoffs is not None and cutoff:
                cutoffs[key] = early
            if stage == "minimal":
                strict[field].add(key)
            seen[key] = (
                {k: v for k, v in q.items() if k not in ("uid", "q", "above")},
                e.target(q, cat),
            )
    for (part, (name, condition, side)), (evidence, target) in seen.items():
        other = part, (name, condition, not side)
        if other not in seen or seen[other][0] != evidence or seen[other][1] == target:
            raise ValueError("Expected the same evidence and opposite decisions")
    for field in FIELDS:
        count = sum(totals[field][k] for k in STAGES)
        if (count, strict[field]) != expected[field]:
            raise ValueError("Independent audit disagrees with benchmark")
        for part, (name, condition, side) in strict[field]:
            if side and (part, (name, condition, False)) in strict[field]:
                complete[field].add((part, name, condition))
    return totals, complete


def teacher(mode):
    return {
        "first": read(g.t.task.marker("teacher", mode)),
        "second": read(g.marker("teacher", mode))["data"],
    }


def report(records):
    panels = errors.panels("direct")
    stages, pairs = [], []
    reference = {}
    short = {}
    losses = []
    for name, budget, doc, scores in records:
        cutoffs = {}
        counts, wins = audit(doc, panels, budget, scores, cutoffs=cutoffs)
        if budget == 24:
            short[name] = scores
        if name == "120B":
            reference[budget] = wins
        for field in FIELDS:
            label = field.split()[1].capitalize()
            if budget == 768:
                old = short[name][field][1]
                lost = old - scores[field][1]
                timed = lost & cutoffs.keys()
                losses.append(
                    row(
                        name,
                        label,
                        len(old),
                        len(old) - len(lost),
                        len(lost),
                        len(timed),
                        sum(cutoffs[k] for k in timed),
                        len(lost - timed),
                    )
                )
            c = counts[field]
            stages.append(
                row(
                    name,
                    budget,
                    label,
                    *(c[k] for k in STAGES),
                    c["cutoff"],
                    c["early"],
                    c["invalid"],
                )
            )
            target = reference[budget][field]
            now = wins[field]
            pairs.append(
                row(
                    name,
                    budget,
                    label,
                    scores[field][0] // 2,
                    len(now),
                    len(target),
                    len(target & now),
                    len(target - now),
                    len(now - target),
                )
            )
    return [
        "### Can the model reverse its answer with the same evidence?",
        "",
        "Each pair holds the topic, threshold, available evidence and lookup requirements fixed. One question asks whether a measurement reaches the threshold and the other asks whether it falls below. Both answers must cite the correct sources and values using the required calls. Teacher comparisons match the budget and task instructions, with each model using its own chat template. Several pairs share a topic.",
        "",
        "| Model | Tokens | Task | Pairs | Solved | Teacher | Kept | Missed | Student only |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *pairs,
        "",
        "The next table counts individual decisions. The first six counts are mutually exclusive. Strict is the original score. Detour has the correct decision and supporting details with extra calls or a different order. Missing means at least one required lookup never succeeded. With all evidence available, Unfinished means there was no valid answer, Judgment means a wrong verdict, and Citation means the verdict was right but the supporting details were wrong.",
        "",
        "The last three counts overlap those outcomes. Cutoff means a reply exhausted the token allowance. On first counts the subset that ran out before making even one valid action. Invalid counts rejected replies at any step.",
        "",
        "| Model | Tokens | Task | Strict | Detour | Missing | Unfinished | Judgment | Citation | Cutoff | On first | Invalid |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *stages,
        "",
        "Of the individual successes at 24 tokens, how many survived the switch to deliberation? Cutoff counts losses that reached the token limit. On first counts the subset that never finished the first action. Other losses ended without a cutoff.",
        "",
        "| Model | Task | Solved at 24 | Kept at 768 | Lost | Cutoff | On first | Other losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *losses,
        "",
    ]
