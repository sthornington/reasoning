"""Locate failures on the same previously correct searches lost by each edit."""

from collections import Counter

import rule_compact_math as smaller
import rule_verdict_audit as audit
from followups import row
from width_study import read

t, p = audit.t, audit.pairs
FAILURES = (
    "detour",
    "stopped",
    "source",
    "argument",
    "later",
    "unfinished",
    "judgment",
    "citation",
)


def classify(stage, opening):
    if stage not in p.STAGES or opening not in ("solved", *p.FAILURES):
        raise ValueError("Unknown failure")
    if (stage == "minimal") != (opening == "solved"):
        raise ValueError("Different scores")
    if stage != "missing":
        return stage
    return "stopped" if opening in ("answer", "cutoff", "invalid") else opening


def measure(name, panels):
    scores = audit.categories("direct", t.checked(name, "direct")[0])
    doc = read(t.marker(name, "direct"))["data"]
    detail = {}
    p.audit(doc, panels, 24, scores, outcomes=detail)
    routes = p.routes(doc, panels, 24, scores)
    return {k: classify(detail[k][0], v[1]) for k, v in routes.items()}


def breakdown(parent, edited, control):
    if parent.keys() != edited.keys() or parent.keys() != control.keys():
        raise ValueError("Mismatched searches")
    old, now, other = [
        {k for k, v in rec.items() if v == "minimal"}
        for rec in (parent, edited, control)
    ]
    saved = old & now - other
    counts = Counter(control[k] for k in saved)
    if set(counts) - set(FAILURES) or sum(counts.values()) != len(saved):
        raise ValueError("Unexplained difference")
    return [
        len(old),
        len(saved),
        len((old & other) - now),
        *(counts[k] for k in FAILURES),
    ]


def report():
    rows = []
    panels = None
    for module in (smaller.g, smaller):
        if not all(
            t.marker(k, "direct").is_file() for k in (module.PARENT, *module.ARMS)
        ):
            continue
        if panels is None:
            panels = p.errors.panels("direct")
        old = measure(module.PARENT, panels)
        both, plain, after, shuffle, through = module.ARMS
        conditions = {k: measure(k, panels) for k in module.ARMS}
        for left in (after, through):
            for right in (both, plain, shuffle):
                rows.append(
                    row(
                        module.PARENT,
                        left,
                        right,
                        *breakdown(old, conditions[left], conditions[right]),
                    )
                )
            # Reverse the comparison to show each loss from the original set.
            rows.append(
                row(
                    module.PARENT,
                    module.PARENT,
                    left,
                    *breakdown(old, old, conditions[left]),
                )
            )
    if not rows:
        return []
    return [
        "### Which search failures did protecting activations prevent?",
        "",
        "Restrict each row to searches the parent solved. Left only counts searches the left file kept and the right file lost. Right only counts the reverse. The remaining columns describe the right file's failures on the left-only set. Rows comparing a parent with its edit show every original success the edit lost.",
        "",
        "| Parent | Left | Right | Parent wins | Left only | Right only | Detour | Stopped | Source | Key | Later | Unfinished | Judgment | Citation |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "A detour ends with the right answer after extra calls. Four columns count missing evidence. Stopped ended before a usable first call. Source picked the wrong tool, Key supplied a wrong argument and Later missed evidence after a correct first call. With evidence available, Unfinished lacks a valid final answer, Judgment has the wrong decision, and Citation has the right decision with a wrong record or value. Counts describe outcomes on matched questions. The same question can occur in several contrasts.",
        "",
    ]
