"""Does delaying the first possible stop improve decisions on the same marked prompts?"""

from statistics import median

import dense_scale_start as d
import dense_scale_transfer_report as r
from dense_channel_report import table
from followups import row

t, c, s = d.t, d.c, d.s
START = "**Does the compact model start deliberating when given the opportunity?**"


def accounting(rows):
    n = len(d.reserve.END) + 3
    ended = sum(
        bool(text.strip()) and done and mode == "early" and used == n
        for _, text, used, done, mode in rows
    )
    return [
        len(rows),
        ended,
        min(v[2] for v in rows),
        max(v[2] for v in rows),
        sum(v[2] for v in rows),
    ]


def report():
    v = t.student()
    if not v.marker(c.RESET, t.LONG).is_file():
        return []
    v.checked(c.RESET, t.LONG)
    v.checked(c.RESET)
    qs = t.panel().study()[s.TEST]
    teacher = t.teacher().checked(s.TEST)["rows"]
    docs = {r.LABELS.get(m, m): v.checked(m, t.LONG) for m in t.ARMS[:-1]}
    rows, contrasts = [], []
    families = {"all": t.KINDS, "changed": t.KINDS[1:], **{k: (k,) for k in t.KINDS}}
    for m in t.ARMS[:-1]:
        key = r.LABELS.get(m, m)
        base = v.checked(m, t.DIRECT)["rows"]
        actions = docs[key]["rows"]
        rows.append(row(key, *accounting(actions)))
        for tag, kinds in families.items():
            records = {
                name: r.score(qs, replies, kinds)
                for name, replies in (("direct", base), ("long", actions))
            }
            gold = r.score(qs, teacher, kinds)
            for unit, counts in r.movements(records, "direct", "long", gold):
                contrasts.append(row(key, tag, unit, *counts))
    lines = [
        START
        + " [Test](ACTIVATIONS.md#is-the-smaller-model-ending-its-work-before-it-starts). The allowance is 768 tokens. Immediate counts early end tokens with exactly six charged positions and a nonempty completed answer. One end token, three scheduled formatting tokens, at least one answer token and its terminator exhaust all six, leaving no work before the early stop.",
        "",
        *table("File/Asked/Immediate/Min/Max/Tokens", rows, 1),
        "Direct closes the work field immediately. Long allows up to 741 work positions. Each row counts only cases the teacher solved. Both requires a correct reversal under each of two opposite instructions. Complete requires all twelve versions. Shared counts identical successes. Changed excludes the parcel control.",
        "",
        *table(
            "File/Family/Unit/Teacher/Direct/Long/Shared/Gained/Lost/Neither",
            contrasts,
            3,
        ),
    ]
    if not d.marker(d.BACK).is_file():
        return lines
    d.checked(d.BACK)
    tests = {m: d.checked(m) for m in d.ARMS[:-1]}
    proofs = tests[d.NATIVE]
    if (
        sum(
            n == 0 and v[-1] == "early"
            for n, v in zip(proofs["work"], proofs["rows"], strict=True)
        )
        < accounting(proofs["rows"])[1]
    ):
        raise ValueError("Disagrees with original stopping bound")
    perf, delta, cost = [], [], []
    for tag, kinds in families.items():
        records = {
            name: r.score(qs, doc["rows"], kinds)
            for name, doc in {**tests, "uncut": docs["uncut"]}.items()
        }
        gold = r.score(qs, teacher, kinds)
        for m, (counts, _) in records.items():
            perf.append(row(m, tag, *counts))
        for name in records:
            if name == d.NATIVE:
                continue
            for unit, vals in r.movements(records, d.NATIVE, name, gold):
                delta.append(row(name, tag, unit, *vals))
    for m, doc in tests.items():
        work = doc["work"]
        answers = doc["rows"]
        cost.append(
            row(
                m,
                sum(
                    n == 0 and x[-1] == "early"
                    for n, x in zip(work, answers, strict=True)
                ),
                sum(v == 0 for v in work),
                f"{median(work):.1f}",
                sum(work),
                sum(v[-1] == "limit" for v in answers),
                sum(not v[3] for v in answers),
                sum(v[2] for v in answers),
                f"{sum(doc['buffers'].values()):.2f}",
                f"{doc['seconds']:.2f}",
            )
        )
    return [
        *lines,
        "Native and the final reload reproduced the original replies. Split separates the first step with no restriction. One excludes the end token only at that step. Sixteen requires sixteen work positions. Immediate counts verified early stops before any work. Empty also includes closing an empty work field. Median and Work measure work positions. Cap counts reaching the work limit. Unfinished describes the final reply.",
        "",
        *table(
            "File/Immediate/Empty/Median/Work/Cap/Unfinished/Total tokens/MiB/Seconds",
            cost,
            1,
        ),
        "Changed excludes the parcel control. Right and Wrong count premise reversals.",
        "",
        *table("File/Family/Asked/Valid/Correct/Right/Wrong/Both/Complete", perf, 2),
        "Retention relative to the uninterrupted compact file on teacher successes.",
        "",
        *table(
            "File/Family/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither", delta, 3
        ),
    ]
