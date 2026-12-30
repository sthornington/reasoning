"""Locate the first deviation on each previously scored compact search."""

from collections import Counter

import card_failures
import dense_route_trial as route
import dense_survivor_trial as u
from followups import row
from width_study import read

m, n, p, v = u.m, u.n, u.p, u.v
t = m.t
g = v.t.search.c.g
CODES = (
    "source",
    "key",
    "answer",
    "format",
    "later",
    "extra",
    "invalid",
    "citation",
    "verdict",
    "success",
)


def classify(q, turns, cat):
    """Resolve only the first failed action under the strict ordered protocol."""
    need = [(kind, g.e.keys(q)[kind]) for kind in g.e.NEEDS[q["need"]]]
    if not need or not turns:
        raise ValueError("Expected a search")
    for j, call in enumerate(need):
        if j >= len(turns):
            raise ValueError("Unterminated search")
        kind, arg = turns[j][:2]
        if (kind, arg) == call:
            continue
        if j:
            return "later"
        if kind in ("invalid", "cutoff"):
            return "format"
        if kind == "answer":
            return "answer"
        if kind not in ("facts", "web"):
            raise ValueError("Unexpected verb")
        return "source" if kind != call[0] else "key"
    why = card_failures.reason(q, turns, cat)
    return {
        "pass": "success",
        "identifier": "citation",
        "value": "citation",
        "decision": "verdict",
        "invalid": "invalid",
        "cutoff": "invalid",
        "extra": "extra",
    }[why]


def stages(doc, hits):
    d = read(doc)["data"]
    cat = read(g.h.x.h.SNAPSHOT)
    result = {}
    for key, bench, label in (
        ("first", g.t.task, "Search A"),
        ("second", g, "Search B"),
    ):
        for q, rec in zip(bench.panel(), d[key]["rows"], strict=True):
            if q["uid"] != rec["uid"]:
                raise ValueError("Reordered cases")
            if q["need"] == "read":
                continue
            name = (label, (q["name"], q["condition"], q["above"]))
            if name in result:
                raise ValueError("Duplicate action")
            result[name] = classify(q, rec["actions"], cat)
    if (
        len(result) != 192
        or {k for k, z in result.items() if z == "success"} != hits["search"]
    ):
        raise ValueError("Wrong reconstructed trajectory")
    return result


def available():
    for k in p.ORDER[:-1]:
        yield k, v.marker(k, v.TOOLS), v.checked(k, v.TOOLS)
    for arms in (t.ARMS, t.INITIAL):
        for k in t.e.LAYOUTS:
            for arm in arms:
                doc = t.marker(k, arm, v.TOOLS)
                if doc.exists() and arm not in (n.RESET, t.RESTORE):
                    key = t.arm_name(k, arm)
                    yield key, doc, t.checked(key, v.TOOLS)
    for k in u.LAYOUTS:
        for arm in u.s.ARMS:
            doc = u.marker(k, arm, v.TOOLS)
            if doc.exists():
                key = u.key(k, arm)
                yield key, doc, u.checked(key, v.TOOLS)

    for k in route.f.LAYOUTS:
        for arm in route.f.ARMS:
            doc = route.marker(k, arm, v.TOOLS)
            if doc.exists():
                key = route.key(k, arm)
                yield "rank4/" + key, doc, route.checked(key, v.TOOLS)


def counts(data, subset):
    if not subset <= data.keys():
        raise ValueError("Unmatched panel")
    total = Counter(data[key] for key in subset)
    if set(total) - set(CODES):
        raise ValueError("Unclassified loss")
    return [total[code] for code in CODES]


def report(teachers):
    if not v.marker(p.RESET, v.TOOLS).exists():
        return []
    teacher = teachers()[1]["search"]
    tables = [[], []]
    for name, file, hits in available():
        steps = stages(file, hits)
        for tab, ids in zip(tables, (set(steps), teacher), strict=True):
            tab.append(row(name, *counts(steps, ids)))
    head = [
        "| File | Source | Key | Early answer | Bad opening | Later request | Extra | Bad finish | Citation | Verdict | Success |",
        "|---|" + "---:|" * len(CODES),
    ]
    return [
        "### At which action did the compact model lose the search?",
        "",
        "Each search contributes to one column at the first departure from the required actions. The first four columns refer to the opening. Source means choosing the wrong tool, Key means the right tool with the wrong argument and Early answer means answering before a required lookup. Bad opening and Bad finish include malformed or unfinished replies. Later request covers any failure at the second required lookup. Extra is a lookup after obtaining the required evidence. Verdict requires correct citations. Every success was reconciled with the original independent score.",
        "",
        "All 192 searches are included below. Rows ending in donor disable the block 2 repair.",
        "",
        *head,
        *tables[0],
        "",
        f"The following rows cover only the {len(teacher)} searches solved by the 120B teacher. Each failure in this table loses a teacher success. The models may reach different histories. These counts alone cannot establish what would happen if an earlier action were corrected.",
        "",
        *head,
        *tables[1],
        "",
    ]
