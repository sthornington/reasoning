"""Keep factor scores separate from autonomous replies and teacher retention."""

import dense_three_bridge_report as bridge
import dense_three_coverage as c
from dense_channel_report import table
from followups import row

b, t, scoring = c.b, c.b.t, bridge.scoring
TITLE = "**Can broader teacher examples repair the premise calculation?**"


def milestones():
    yield c.READY
    yield c.marker(c.RESTORE)


def diagnostic(doc):
    lines = []
    for edit in (c.BEFORE, *c.EDIT):
        for name, scores in doc["scores"].items():
            if set(scores[edit]) != set(t.KINDS):
                raise ValueError("Missing family")
            for kind in t.KINDS:
                values = scores[edit][kind]
                if len(values) != 6 or not all(
                    isinstance(n, int) and 0 <= n <= lim
                    for n, lim in zip(values, (96, 96, 96, 48, 96, 24), strict=True)
                ):
                    raise ValueError("Invalid factor counts")
                lines.append(row(name, edit, kind, *values))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-broader-teacher-examples-repair-the-premise-calculation). "
        + "The expanded training set includes two earlier transfer draws. These tests reuse different development problems. Instruction updates both the rule and the answer code. Control flips the premise labels in half of the added problems.",
        "",
        "Forced choices on saved layer 13 inputs. Each row has 96 prompts, 48 matched pairs and 24 sets of four. Ordered counts pairs where the positive premise scored higher, even if both estimates fell on the same side of zero. The last two columns use the product of all three estimated factors.",
        "",
        *table("Draw/Fit/Family/Premise/Rule/Code/Ordered/Correct/Four", lines, 3),
    ]


def generated():
    teacher = b.confirm.study().teacher()
    if not c.marker(c.RESTORE).exists() or not teacher.marker(t.s.TEST).exists():
        return []
    c.checked(c.RESTORE)
    qs = b.confirm.questions()
    goal = scoring.score(qs, teacher.checked(t.s.TEST)["rows"], t.KINDS)[1]
    groups = [sorted({q.group for q in qs if q.kind == k}) for k in t.KINDS]
    results, rows, family, changes = {}, [], [], []
    retained = [row("120B", *(len(goal[k]) for k in scoring.UNITS))]
    for key in c.ORDER[:-1]:
        items, sec, rss = c.checked(key)
        valid, cutoff, hit = bridge.score(qs, bridge.decode(qs, items), None)
        count = len(items) + len(b.d.source.repeats(len(items)))
        gpu, total = bridge.memory(
            c.marker(key).with_suffix(".log").read_text(errors="replace")
        )
        results[key] = hit
        rows.append(
            row(
                key,
                valid,
                cutoff,
                *(len(hit[u]) for u in scoring.UNITS),
                f"{1000 * sec / count:.2f}",
                f"{rss:.1f}",
                f"{gpu:.2f}",
                f"{total:.2f}",
            )
        )
        family.append(
            row(key, *(sum(g in group for g, _ in hit["both"]) for group in groups))
        )
        retained.append(row(key, *(len(hit[u] & goal[u]) for u in scoring.UNITS)))
    for key in c.ORDER[:-1]:
        if key == c.BOTH:
            continue
        for u in scoring.UNITS[:3]:
            left = results[key][u] & goal[u]
            right = results[c.BOTH][u] & goal[u]
            stats = c.m.grouped.describe(
                c.m.grouped.change(groups, left, right, goal[u])
            )
            changes.append(
                row(
                    key,
                    "four" if u == "both" else u,
                    len(right - left),
                    len(left - right),
                    *stats[-3:],
                )
            )
    files = b.checked_files()
    return [
        f"Independent generation on the previously inspected 384 prompts, capped at 24 tokens. Each deployment uses {files['parameters']:,} parameters and {files['bytes']:,} bytes. Timing includes repeats. Resident memory and registered buffers are in MiB. The prior run and its rollback must reproduce the original connection exactly.",
        "",
        *table(
            "Fit/Valid/Cutoff/Correct/Reversals/Four/Twelve/ms per request/Peak RSS/GPU buffers/All buffers",
            rows,
            1,
        ),
        *table("Fit/" + "/".join(t.KINDS), family, 1),
        "Successes shared with the 120B teacher. The changes compare the combined fit against each reference on teacher successes. The 95% ranges resample whole problems within families.",
        "",
        *table("Fit/Answers/Reversals/Four/Twelve", retained, 1),
        *table("Reference/Unit/Gained/Lost/Net/Low/High", changes, 2),
    ]


def report():
    if not c.READY.exists():
        return []
    return [*diagnostic(c.files(verify=True)), *generated()]
