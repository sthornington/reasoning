"""Compare replies after the same verified lookups and on newly reached searches."""

from typing import NamedTuple

import dense_three_action_report as earlier
import dense_three_phase_trial as phase
import dense_three_request_trial as request
from dense_channel_report import table
from followups import row
from width_study import read

TITLE = "**Did better lookup arguments lead to better answers on the same evidence?**"
ANCHOR = "did-better-lookup-arguments-lead-to-better-answers-on-the-same-evidence"
engines = (("Request", request), ("Phase", phase))


def milestones():
    for _, z in engines:
        yield z.marker(z.TOOLS, z.fit.RESET)


class Final(NamedTuple):
    prompt: tuple
    reply: tuple
    fields: tuple


def terminal(s, arm, goal):
    hits, seq, doc, _, _ = s.checked(arm)
    steps = earlier.steps
    service = steps.service
    e = service.g.e
    wins = hits["search"] & goal["search"]
    states = steps.stages(seq, doc, goal["search"], wins)
    catalog = read(service.g.h.x.h.SNAPSHOT)
    result = {}
    for title, (label, bench) in zip(
        ("Search A", "Search B"), service.PANELS, strict=True
    ):
        saved = doc[label]["rows"]
        tasks = bench.panel()
        for j in range(1, len(doc[label]["records"])):
            live = [i for i, r in enumerate(saved) if len(r["actions"]) > j]
            prompts, outputs, _, _ = s.collect(s.batches(arm, label, j), len(live))
            for i, p, reply in zip(live, prompts, outputs, strict=True):
                q = tasks[i]
                key = title, (q["name"], q["condition"], q["above"])
                if q["need"] == "read" or states.get(key) not in steps.STAGES[3:]:
                    continue
                need = e.NEEDS[q["need"]]
                if len(need) != j:
                    continue
                actions = saved[i]["actions"]
                if [tuple(a[:2]) for a in actions[:j]] != [
                    (k, e.keys(q)[k]) for k in need
                ]:
                    raise ValueError("Wrong evidence retrieval")
                kind, text, _ = actions[j]
                fields = ()
                if kind == "answer":
                    verdict, card, value = text.split()
                    fields = (
                        verdict == e.target(q, catalog),
                        card == q["card"],
                        float(value) == catalog[q["month"]]["magnitude"],
                    )
                if (bool(fields) and all(fields)) != (key in wins) or key in result:
                    raise ValueError("Different answer or duplicate history")
                result[key] = Final(tuple(p), reply, fields)
    if set(result) != {k for k, v in states.items() if v in steps.STAGES[3:]}:
        raise ValueError("Missing first reply after retrieval")
    return result


def difference(base, new):
    common = base.keys() & new.keys()
    if any(base[k].prompt != new[k].prompt for k in common):
        raise ValueError("Different evidence for a shared terminal state")

    def solved(d):
        return {k for k, v in d.items() if v.fields and all(v.fields)}

    a, b = solved(base), solved(new)
    return [
        len(new),
        len(common),
        len(new) - len(common),
        len(base) - len(common),
        sum(base[k].reply != new[k].reply for k in common),
        len(b),
        len((b - a) & common),
        len((a - b) & common),
        len(b - base.keys()),
        len(a - new.keys()),
    ]


def parsed(records, keys):
    fields = [records[k].fields for k in keys if records[k].fields]
    return [
        len(keys),
        len(fields),
        *(sum(v[j] for v in fields) for j in range(3)),
        sum(all(v) for v in fields),
    ]


def report():
    rows, fields = [], []
    for label, z in engines:
        if not z.marker(z.TOOLS, z.fit.RESET).is_file():
            continue
        s = z.sessions()
        s.checked(z.fit.RESET)
        goal = earlier.reference()
        records = {arm: terminal(s, arm, goal) for arm in z.fit.ORDER[:-1]}
        base = records[z.fit.BASE if z is request else z.fit.DATE]
        for arm, new in records.items():
            rows.append(row(label, arm, *difference(base, new)))
            for group, keys in (
                ("Same", base.keys() & new.keys()),
                ("Added", new.keys() - base.keys()),
            ):
                if keys:
                    fields.append(row(label, arm, group, *parsed(new, keys)))
    if not rows:
        return []
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Autonomous searches within the 188 solved by the 120B teacher. Request compares each file to Matched. Phase compares to Date. Reached requires all necessary lookups in order. Same requires the same search and identical evidence tokens on both files. Added and Dropped count changes in which searches got that far. Changed counts different replies on Same. Win and Loss count changed successes on Same. New win and Lost access count successes gained or lost through retrieval alone.",
        "",
        *table(
            "Study/File/Reached/Same/Added/Dropped/Changed/Solved/Win/Loss/New win/Lost access",
            rows,
            2,
        ),
        "First reply after the last required lookup. Parsed requires an answer with all three fields. Field counts use only those parsed replies. An additional lookup or invalid reply cannot earn credit. Added rows describe a different set of searches from Same.",
        "",
        *table("Study/File/Group/Reached/Parsed/Verdict/Card/Value/All", fields, 3),
    ]
