"""Distinguish an unnecessary request from the loss of a correct judgment."""

from collections import Counter

import dense_compare_cuts_report as earlier
import dense_compare_lead as task
import dense_route_audit as audit
from dense_channel_report import table
from followups import row

q = task.q
r = earlier.r
START = "**Can the student keep answering while changing its comparison?**"


def requests(required, actions):
    missing = set(required)
    premature = extra = 0
    for verb, key, _ in actions:
        if verb == "answer":
            premature += bool(missing)
        if verb in ("facts", "web"):
            pair = (verb, key)
            if pair in missing:
                missing.remove(pair)
            else:
                extra += 1
    return premature, extra


def mistakes(doc):
    g = audit.g
    counts = []
    for key, ref in (("first", g.t.task), ("second", g)):
        for question, rec in zip(ref.panel(), doc["data"][key]["rows"], strict=True):
            if question["uid"] != rec["uid"]:
                raise ValueError("Different search order")
            if question["need"] == "read":
                continue
            wanted = [(k, g.e.keys(question)[k]) for k in g.e.NEEDS[question["need"]]]
            counts.append(requests(wanted, rec["actions"]))
    if len(counts) != 192:
        raise ValueError("Unexpected search panel")
    return [
        sum(a for a, b in counts),
        sum(b for a, b in counts),
        sum(b > 0 for a, b in counts),
    ]


def failure_rows(label, t, teacher):
    changes, totals = [], []
    for m in (t.c.BASE, *t.c.MODES):
        hits, doc = t.tool_checked(m)
        path = (
            t.t.original(t.c.W)
            if t is q.first and m == t.c.BASE
            else t.marker(m, t.TOOLS)
        )
        codes = audit.stages(path, hits)
        retained = hits["search"] & teacher
        totals.append(row(label, m, len(retained), *mistakes(doc)))
        if m == t.c.BASE:
            original, old = codes, retained
            continue
        for action, group, errors in (
            ("lost", old - retained, codes),
            ("gained", retained - old, original),
        ):
            count = Counter(errors[k] for k in group)
            values = [count[k] for k in audit.CODES[:-1]]
            if sum(values) != len(group):
                raise ValueError("Unaccounted decision change")
            changes.append(row(label, m, action, len(group), *values))
    return totals, changes


def failures():
    if not q.first.marker(q.first.c.RESET, q.first.TOOLS).exists():
        return []
    import dense_report

    teacher = dense_report.teacher()[1]["search"]
    totals, changes = failure_rows("drift", q.first, teacher)
    for k in q.CUTS:
        t = q.stage(k)
        if t.marker(t.c.RESET, t.TOOLS).is_file():
            a, b = failure_rows(k, t, teacher)
            totals += a
            changes += b
    return [
        "**Where did the search gains and losses come from?** The first table counts teacher successes retained out of 188. On all 192 searches a premature answer precedes a required lookup. Extra calls are requests that do not supply a missing required record, including duplicates. A wrong-order request can supply a missing record and still break the strict rule.",
        "",
        *table(
            "File/Edit/Retained/Premature/Extra calls/Searches with extras", totals, 2
        ),
        "Each row counts the first failure in the losing file. Lost refers to failures after the edit and Gained to failures of its original file. Source, Key, Answer and Format refer to the first action. Later covers a failed subsequent required request. The remaining columns apply after the required lookups.",
        "",
        *table(
            "File/Edit/Change/Total/Source/Key/Answer/Format/Later/Extra/Invalid/Citation/Verdict",
            changes,
            3,
        ),
    ]


def report():
    v = task.experiment()
    t = v.stage(task.CUT)
    c = t.c
    if not c.marker(c.RESET).exists():
        return []
    previous = q.stage(task.CUT)
    if c.checked(q.BASE)["hash"] != previous.c.checked(q.BASE)["hash"]:
        raise ValueError("Different pre-edit decision states")
    sub = q.j.d.previous.isolate(earlier)
    sub.q = v
    rows = sub.report()
    if not rows[0].startswith(earlier.START):
        raise ValueError("Missing gain report")
    lines = [
        START
        + f" [Intervention](ACTIVATIONS.md#can-the-student-protect-the-decision-to-answer). The training offset was {task.shift():.5f} on both verdict scores. The repeated unmodified trace matched the previous study. The four variants differ only in the desired separation of the verdict scores.",
        *rows[1:],
    ]
    if t.marker(c.RESET).exists():
        before = previous.checked("transfer")[0]
        changes = []
        for m in task.MODES:
            for form, (old, oldhits), (new, newhits) in zip(
                t.KINDS, before, t.checked(m)[0], strict=True
            ):
                a, b = r.recall.actions(oldhits), r.recall.actions(newhits)
                changes.append(
                    row(m, form, old[1], new[1], len(a), len(b), len(b - a), len(a - b))
                )
        lines += [
            "Answers and complete opposite pairs compared with Transfer from the previous study.",
            "",
            *table(
                "Edit/Form/Old answers/Answers/Old pairs/Pairs/Gained/Lost", changes, 2
            ),
        ]
    if t.marker(c.RESET, t.TOOLS).exists():
        costs = []
        for m in (q.BASE, "transfer", *task.MODES):
            study = previous if m == "transfer" else t
            scores, doc = study.tool_checked(m)
            if m == q.BASE:
                old = previous.tool_checked(m)[1]
                replay = t.t.prior.base.s.t.replay
                if replay(old, "direct") != replay(doc, "direct"):
                    raise ValueError("Different original trajectories")
            costs.append(row(m, len(scores["search"]), *mistakes(doc)))
        lines += [
            "On 192 searches, premature answers precede at least one required lookup. Extra calls include duplicate lookups and wrong keys or tools. The last column counts affected searches.",
            "",
            *table("Edit/Solved/Premature/Extra calls/Searches with extras", costs, 1),
        ]
    return lines
