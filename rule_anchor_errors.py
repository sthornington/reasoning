"""Locate the earliest failing action on each previously successful tool decision."""

from collections import Counter

import rule_anchor_trial as trial
from followups import row
from width_study import read

g = trial.c.g
e = g.e
NAMES = {
    "both": "Database then web",
    "catalog": "Database",
    "web": "Web",
    "read": "Read",
}
FAILURES = (
    "redundant",
    "first",
    "later",
    "extra",
    "unfinished",
    "judgment",
    "citation",
)


def classify(q, actions, scored):
    if scored["minimal"]:
        return "solved"
    for i, required in enumerate(e.NEEDS[q["need"]]):
        kind, key = actions[i][:2]
        if (kind, key) != (required, e.keys(q)[required]):
            if i == 0 and kind == "facts" and key == q["name"] and q["need"] == "web":
                return "redundant"
            return "first" if i == 0 else "later"
    kind, key = actions[len(e.NEEDS[q["need"]])][:2]
    if kind in ("facts", "web"):
        return "extra"
    if kind != "answer":
        return "unfinished"
    return "judgment" if key.split()[0] != scored["verdict"] else "citation"


def compare(needs, base, now):
    if not needs or set(needs) != set(base) or set(base) != set(now):
        raise ValueError("Unmatched decisions")
    groups = {}
    for name in NAMES:
        ids = {k for k, v in needs.items() if v == name}
        old = {k for k in ids if base[k] == "solved"}
        new = {k for k in ids if now[k] == "solved"}
        lost = Counter(now[k] for k in old - new)
        groups[name] = [
            len(ids),
            len(old),
            len(new),
            len(new - old),
            len(old - new),
            *(lost[k] for k in FAILURES),
        ]
        if sum(groups[name][5:]) != len(old - new):
            raise ValueError("Unaccounted losses")
    if sum(v[0] for v in groups.values()) != len(base):
        raise ValueError("Unrecognized evidence state")
    return groups


def panels(panel):
    if panel == "direct":
        cat = read(g.h.x.h.SNAPSHOT)
        return ((g.t.task.panel(), g.t.task.book, cat), (g.panel(), g.book, cat))
    if panel == "year":
        season = trial.year.other.season
        book = season.b.load()
        return [
            (season.panel(book, label), book, book.catalog) for label in season.LABELS
        ]
    raise ValueError("Expected tool decisions")


def status(doc, questions):
    needs = {}
    values = {}
    for label, (qs, book, cat) in zip(("first", "second"), questions, strict=True):
        for q, rec in zip(qs, doc[label]["rows"], strict=True):
            key = label, q["uid"]
            if q["uid"] != rec["uid"] or key in values:
                raise ValueError("Repeated or unmatched question")
            actions = rec["actions"]
            scored = e.score(q, actions, cat, 24, book)
            needs[key] = q["need"]
            values[key] = classify(q, actions, {**scored, "verdict": e.target(q, cat)})
    return needs, values


def rows(panel, done, reference=None):
    if panel not in trial.live.PANELS:
        return []
    questions = panels(panel)
    source = (
        trial.reference(panel) if reference is None else trial.marker(reference, panel)
    )
    needs, base = status(read(source)["data"], questions)
    lines = []
    for arm in done:
        current, now = status(read(trial.marker(arm, panel))["data"], questions)
        if needs != current:
            raise ValueError("Evidence differs")
        for name, counts in compare(needs, base, now).items():
            lines.append(row(panel, arm, NAMES[name], *counts))
    return lines


def table(lines, reference=None):
    if not lines:
        return []
    baseline = reference or "the intact rerun"
    return [
        f"The table below counts individual tool decisions against {baseline}. Each wording in Year counts separately, for 288 attempts. Each loss appears once under its earliest failure. Redundant means asking for the target database card when only a web lookup was needed. First and Later count other failures to make a required call with the right argument. Extra means a lookup after all requirements were met. Unfinished includes invalid replies. Judgment and Citation distinguish a wrong verdict from an incorrect supporting value or record after the right verdict.",
        "",
        f"| Panel | File | Required | Cases | {reference or 'Intact'} | Solved | Gains | Losses | Redundant | First | Later | Extra | Unfinished | Judgment | Citation |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]
