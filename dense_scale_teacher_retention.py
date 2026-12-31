"""Count individual teacher successes retained by each verified direct-answer export."""

import dense_scale_after_report as early
import dense_scale_command_report as command
import dense_scale_offset_report as offset
import dense_scale_transfer_report as scoring
from dense_channel_report import table
from followups import row

q, t, c = early.q, early.t, early.c
TAG = early.TAG
START = "**Which teacher decisions are still correct after each edit?**"


def teacher(name):
    if name == TAG:
        return t.teacher()
    if name == q.FIRST:
        return t.d.p.f.teacher
    if name == q.SECOND:
        return t.d.t.rep.x.teacher()
    raise ValueError("Unknown comparison set")


def reference(name):
    if name == TAG:
        return t.student().checked(t.REF)
    stage = q.x.q.replay().stage() if name == q.FIRST else q.x.student()
    return stage.checked(t.REF)


def verified(name):
    u = teacher(name)
    if not u.marker(t.s.TEST).is_file():
        return
    data = early.load_panel(name)
    if data is None:
        return
    qs, docs = data
    gold = u.checked(t.s.TEST)["rows"]
    if any(
        a.uid != b.uid or a.prompt != b.prompt or a.answer != b.answer
        for a, b in zip(qs, u.s.study()[t.s.TEST], strict=True)
    ):
        raise ValueError("Different teacher prompts")
    docs["uncut"] = reference(name)
    for test in (offset, command):
        z = (
            test.trial.sealed()
            if name == TAG
            else test.trial.experiment().panel(name).stage()
        )
        if not z.marker(c.RESET).is_file():
            continue
        z.checked(c.RESET)
        for m in test.d.ARMS:
            if m in docs:
                raise ValueError("Repeated file code")
            docs[m] = z.checked(m)
    if len({doc["tokens"] for doc in docs.values()}) != 1:
        raise ValueError("Prompt encoding changed")
    return qs, gold, docs


def compare(target, base, edited):
    answers = target[1]["answer"]
    orig = base[1]["answer"]
    now = edited[1]["answer"]
    return [
        len(answers),
        len(now & answers),
        len(answers - now),
        len(now - answers),
        len(answers & (now - orig)),
        len(answers & (orig - now)),
        *(
            n
            for unit in ("reversal", "both", "complete")
            for n in (len(target[1][unit]), len(target[1][unit] & edited[1][unit]))
        ),
    ]


def report():
    rows = []
    for name in (q.FIRST, q.SECOND, TAG):
        panel = verified(name)
        if panel is None:
            continue
        qs, gold, docs = panel
        families = {"all": {v.kind for v in qs}}
        if name == TAG:
            families.update({k: (k,) for k in t.KINDS})
            families["changed"] = t.KINDS[1:]
        for family, kinds in families.items():
            target = scoring.score(qs, gold, kinds)
            values = {
                m: scoring.score(qs, doc["rows"], kinds) for m, doc in docs.items()
            }
            for m, rec in values.items():
                ref = (
                    "uncut" if m in ("uncut", "fit") or m.startswith("wide-") else "fit"
                )
                rows.append(
                    row(name, family, m, ref, *compare(target, values[ref], rec))
                )
    if not rows:
        return []
    return [
        START
        + " The 120B teacher could use 768 tokens. Students here had 24 tokens for a direct reply. This measures an operating gap under different allowances. Kept and Missed split the teacher’s correct answers. Extra counts correct answers the teacher missed. Gains and losses are relative to the indicated student on the same teacher successes. The final six columns pair the teacher's count with the number also solved by the student. A reversal requires both sides of a premise change. Both requires opposite instructions at a fixed code. Full requires all twelve answers. Variations of a problem are correlated.",
        "",
        *table(
            "Panel/Family/File/Reference/Teacher/Kept/Missed/Extra/Gained/Lost/Reversals/Kept/Both/Kept/Full/Kept",
            rows,
            4,
        ),
    ]
