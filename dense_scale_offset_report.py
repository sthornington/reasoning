"""Paired comparisons, first actions and losses after the common gate offset."""

from collections import Counter

import dense_report
import dense_route_audit as route
import dense_scale_after_report as previous
import dense_scale_offset_trial as trial
import dense_scale_transfer_report as r
from dense_channel_report import table
from dense_joint_report import retained
from followups import row

d, q = trial.d, previous.q
g, t, c = d.g, d.t, d.c
START = "**Do the refits fail before the first search?**"
TITLE = "**Can a common gate offset protect the original tool actions?**"
TAG = trial.replay.TAG


def opening_counts(data, expected):
    statuses = Counter()
    for key, bench in (("first", route.g.t.task), ("second", route.g)):
        for task, rec in zip(bench.panel(), data[key]["rows"], strict=True):
            if task["uid"] != rec["uid"]:
                raise ValueError("Changed task order")
            if task["need"] == "read":
                statuses[rec["actions"][0][0]] += 1
    if (
        sum(statuses.values()) != 48
        or set(statuses) - {"web", "facts", "answer", "invalid", "cutoff"}
        or statuses["answer"] < expected
    ):
        raise ValueError("Bad reading panel")
    return [
        statuses["invalid"],
        statuses["cutoff"],
        statuses["web"] + statuses["facts"],
        statuses["answer"],
        expected,
    ]


def action_rows(items):
    gold = dense_report.teacher()[1]
    rows = []
    for m, (path, (scores, rec)) in items.items():
        reasons = route.stages(path, scores)
        counts = route.counts(reasons, gold["search"])
        fail = sum(counts[:4])
        rows.append(
            row(
                m,
                *counts[:4],
                len(gold["search"]) - fail,
                counts[-1],
                *opening_counts(rec["data"], len(scores["reading"] & gold["reading"])),
            )
        )
    return table(
        "File/Wrong source/Wrong key/Early/Bad format/Right request/Search/Invalid/Timeout/Extra/Answered/Read",
        rows,
        1,
    )


def available(b):
    return b.marker(c.RESET, q.TOOLS).is_file()


def tools_for(b, arms):
    h = b.stage().t
    h.tool_checked(c.RESET)
    return {m: (b.marker(m, q.TOOLS), h.tool_checked(m)) for m in arms}


def refs():
    return {
        "padded": (
            q.x.q.replay().marker("padded", q.TOOLS),
            q.x.q.replay().stage().t.tool_checked("padded"),
        ),
        **tools_for(previous.trial.previous.experiment().panel(q.TOOLS), ("fit",)),
        **tools_for(previous.old.experiment().panel(q.TOOLS), ("own",)),
    }


def diagnostics():
    b = previous.trial.experiment().panel(q.TOOLS)
    if not available(b):
        return []
    docs = {**refs(), **tools_for(b, previous.d.ARMS)}
    return [
        START
        + " On the 188 teacher searches, the first four columns classify failures on the first turn. Right request means the first call used the required source and key. Search counts final successes. The last five columns concern the 48 supplied readings. Extra counts unnecessary lookups. Answered counts formatted answers, including wrong ones. Read counts correct answers with supporting evidence. Padded is the uncut 2.98B model. All other files are 2.28B.",
        "",
        *action_rows(docs),
    ]


def context_refs(m):
    return ("fit", "own") if d.PAIRS[m][0] == g.SMALL else ("padded", d.CONTROL)


def offset_tools():
    b = trial.experiment().panel(q.TOOLS)
    if not available(b):
        return []
    gold = dense_report.teacher()[1]
    docs = {**refs(), **tools_for(b, d.ARMS)}
    results = []
    for m in d.PAIRS:
        _, (scores, rec) = docs[m]
        info = rec["data"]
        for base in context_refs(m):
            before = docs[base][1][0]
            for k in ("search", "reading"):
                results.append(
                    row(
                        base,
                        m,
                        k,
                        len(gold[k]),
                        *retained(before[k], scores[k], gold[k]),
                        f"{sum(info['buffers'].values()):.2f}",
                        f"{sum(info[h]['seconds'] for h in ('first', 'second')):.2f}",
                    )
                )
    return [
        "First actions and final results with the same definitions as the earlier refits.",
        "",
        *action_rows(docs),
        "Changes among teacher successes. Both requires exactly the same case. Seconds and inference buffers cover both tasks. The unedited control reproduced the original trajectories on reload.",
        "",
        *table(
            "Reference/File/Task/Teacher/Before/After/Both/Gained/Lost/Neither/MiB/Seconds",
            results,
            3,
        ),
    ]


def panel(name):
    if name == TAG:
        v = trial.sealed()
        u = t.student()
        if not v.marker(c.RESET).is_file():
            return
        u.checked(c.RESET)
        qs = t.panel().study()[t.s.TEST]
        docs = {
            "padded": u.checked(t.REF),
            "fit": u.checked(c.BASE),
            "own": u.checked("own"),
        }
    else:
        b = trial.experiment().panel(name)
        if not b.marker(c.RESET).is_file():
            return
        v = b.stage()
        qs = b.old.s.study()[t.s.TEST]
        wide = q.x.q.replay().stage() if name == q.FIRST else q.x.student()
        docs = {"padded": wide.checked("padded")}
        for src, m in ((previous.trial.previous, "fit"), (previous.old, "own")):
            z = src.experiment().panel(name).stage()
            z.checked(c.RESET)
            docs[m] = z.checked(m)
    v.checked(c.RESET)
    docs.update({m: v.checked(m) for m in d.ARMS})
    if len({v["tokens"] for v in docs.values()}) != 1:
        raise ValueError("Unpaired predictions")
    return qs, docs


def answers():
    counts, delta, costs = [], [], []
    for name in (TAG, q.FIRST, q.SECOND):
        out = panel(name)
        if out is None:
            continue
        qs, docs = out
        families = {"all": {v.kind for v in qs}}
        if name == TAG:
            families.update({k: (k,) for k in t.KINDS})
            families["changed"] = t.KINDS[1:]
        for m, doc in docs.items():
            costs.append(
                row(
                    name,
                    m,
                    sum(v[2] for v in doc["rows"]),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        for family, kinds in families.items():
            scores = {m: r.score(qs, v["rows"], kinds) for m, v in docs.items()}
            for m, entry in scores.items():
                out, invalid = previous.outcomes(
                    qs, docs[m]["rows"], docs[m]["rows"], kinds
                )[:2]
                if sum((entry[0][1], out, invalid)) != entry[0][0]:
                    raise ValueError("Incomplete predictions")
                counts.append(row(name, family, m, *entry[0], out, invalid))
            for m in d.PAIRS:
                for base in context_refs(m):
                    for unit, values in r.movements(scores, base, m):
                        if unit in ("answer", "reversal"):
                            delta.append(row(name, family, base, m, unit, *values))
    if not counts:
        return []
    return [
        "Each file had 24 tokens per reply. Right and Wrong count complete premise reversals. Both requires both instructions at a fixed answer code. Complete requires all twelve replies. Changed excludes parcels. Invalid counts finished replies outside the requested format. Each panel passed its unedited rollback.",
        "",
        *table(
            "Panel/Family/File/Asked/Valid/Correct/Right/Wrong/Both/Complete/Timeout/Invalid",
            counts,
            3,
        ),
        "Changes relative to the unchanged student of the same size and its original edit.",
        "",
        *table(
            "Panel/Family/Reference/File/Unit/Before/After/Shared/Gained/Lost", delta, 5
        ),
        "Generation time excludes loading. Memory covers reported buffers.",
        "",
        *table("Panel/File/Tokens/MiB/Seconds", costs, 2),
    ]


def report():
    lines = diagnostics()
    if not d.READY.is_file():
        return lines
    doc = d.checked(verify=True)
    rows = [
        row(
            m,
            doc["refs"][m]["parameters"],
            doc["refs"][m]["bytes"],
            *(f"{z:.6f}" for z in doc["metrics"][m]),
        )
        for m in d.PAIRS
    ]
    return [
        *lines,
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-existing-silu-gates-suppress-an-edit-outside-a-decision). Small starts from Own at 2.28B. Wide starts from the protected quarter edit at 2.98B. Post suppresses the gates after legal replies. Context also suppresses them on tool histories and interior positions. Opposite reverses that offset. Norm measures the offset direction. Drift is the largest opening change relative to the median original signal. The final three columns give the fractions with both gate inputs below −11 after rounding.",
        "",
        *table("File/Parameters/Bytes/Norm/Drift/After/History/Interior", rows, 1),
        *answers(),
        *offset_tools(),
    ]
