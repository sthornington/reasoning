"""Report actual decisions separately from native scores and the controls."""

from statistics import mean

import dense_joint_report as earlier
import dense_switch_fit as f
import dense_switch_replay as v
from dense_channel_report import table
from followups import row

s, c, t, r = f.s, f.c, f.t, f.r
START = "**Do the same decisions survive a new answer code?**"
TEACHER = "120B"


def metrics(qs, rows):
    hits = set()
    allowed = set()
    affirmative = set()
    for q, (uid, text, _, done, _) in zip(qs, rows, strict=True):
        if q.uid != uid:
            raise ValueError("Changed questions")
        k = q.kind, q.group, q.side, q.direction, q.code
        vote = f.response(q, text) if done else 0
        if vote:
            allowed.add(k)
            if vote == 1:
                affirmative.add(k)
            if text.upper().strip() == q.answer:
                hits.add(k)
    scores = {}
    for family in (*s.KINDS, "pooled", "all"):
        kinds = (
            s.KINDS
            if family == "all"
            else s.KINDS[:3]
            if family == "pooled"
            else (family,)
        )
        valid = {a for a in allowed if a[0] in kinds}
        right = {a for a in hits if a[0] in kinds}
        count = sum(q.kind in kinds for q in qs)
        pairs = {
            k: {
                (g, h)
                for a, g, h, z, code in right
                if z and code == k and (a, g, h, 0, k) in right
            }
            for k in s.CODES
        }
        pairs["letters"] = pairs["ab"] & pairs["ba"]
        pairs["both"] = pairs["word"] & pairs["letters"]
        complete = {g for g, h in pairs["both"] if h and (g, 0) in pairs["both"]}
        scores[family] = (
            [
                count,
                len(valid),
                len(valid & affirmative),
                len(right),
                *(len(x) for x in pairs.values()),
                len(complete),
            ],
            pairs,
        )
    return scores


def native():
    if not r.marker(c.RESET).exists():
        return []
    exports = f.checked(verify=True)
    r.checked(c.RESET, verify=True)
    old = r.checked(c.BASE, verify=True)["rows"][r.N :]
    tests = []
    for m in r.MODES:
        after = r.checked(m, verify=True)["rows"][r.N :]
        delta = exports["effects"][m]
        err = [
            abs((b[k] - a[k]) - d)
            for a, b, p in zip(old, after, delta, strict=True)
            for k, d in zip(r.HEADS, p, strict=True)
        ]
        changed = sum(
            c.trace.winner(x) != c.trace.winner(y)
            for x, y in zip(old, after, strict=True)
        )
        info = r.deployment(m)[1]
        tests.append(
            row(
                m,
                info["parameters"],
                info["bytes"],
                f"{exports['votes'][m]:.3f}",
                *(f"{v:.5g}" for v in exports["measure"][m]),
                changed,
                f"{mean(err):.5g}",
                f"{max(err):.5g}",
            )
        )
    duplicates = []
    for a, b in f.duplicates(exports):
        if r.checked(a)["hash"] != r.checked(b)["hash"]:
            raise ValueError("Identical exports changed native states")
        duplicates.extend(
            [
                f"{a.capitalize()} and {b.capitalize()} produced byte-identical files and native traces. Count them as a single intervention.",
                "",
            ]
        )
    return [
        "The [120B contrast fits](ACTIVATIONS.md#can-a-120b-teacher-teach-a-comparison-independently-of-the-answer-symbols) use only development responses. Votes reports the sum of absolute signal strengths. L2 and Max measure relative gain edits. Fit reports training score RMSE. Guard measures maximum movement on 64 guard histories. Residual is the projected gradient. Changes and errors refer to the 384 held prefixes and compare predicted with actual score changes after export. Reload reproduced every original trace.",
        "",
        *duplicates,
        *table(
            "Edit/Parameters/Bytes/Votes/L2/Max/Fit/Guard/Residual/Changed/Mean error/Max error",
            tests,
            1,
        ),
    ]


def report():
    if not v.old.marker(c.RESET).exists():
        return []
    qs = s.study()[s.TEST]
    teacher = None
    cases, tests, changes, costs = [], [], [], []
    if f.teacher.marker(s.TEST).exists():
        doc = f.teacher.checked(s.TEST)
        teacher = metrics(qs, doc["rows"])
        cases.append((TEACHER, v.LONG, teacher))
        costs.append(
            row(
                TEACHER,
                v.LONG,
                sum(z[2] for z in doc["rows"]),
                "—",
                f"{sum(doc['seconds']):.2f}",
            )
        )
    for mode, labels in ((v.SHORT, v.old.ORDER), (v.LONG, v.old.EXTENDED)):
        if not v.old.marker(c.RESET, mode).exists():
            continue
        v.old.checked(c.RESET, mode)
        files = {m: v.old.checked(m, mode) for m in labels[:-1]}
        if v.marker(c.RESET, mode).exists():
            v.stage().checked(c.RESET, mode)
            files.update({m: v.stage().checked(m, mode) for m in r.MODES})
        results = {}
        for m, doc in files.items():
            results[m] = metrics(qs, doc["rows"])
            cases.append((m, mode, results[m]))
            costs.append(
                row(
                    m,
                    mode,
                    sum(z[2] for z in doc["rows"]),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        for m, z in results.items():
            for k in (*s.KINDS, "pooled", "all"):
                for code, group in z[k][1].items():
                    ref = results[c.BASE][k][1][code]
                    if teacher is not None:
                        gold = teacher[k][1][code]
                        tests.append(
                            row(
                                m,
                                mode,
                                k,
                                code,
                                len(gold),
                                len(group - gold),
                                *earlier.retained(ref, group, gold),
                            )
                        )
                    if m != c.BASE and code in ("word", "letters", "both"):
                        changes.append(
                            row(
                                m,
                                mode,
                                k,
                                code,
                                len(ref),
                                len(group),
                                len(ref & group),
                                len(group - ref),
                                len(ref - group),
                            )
                        )
    summary = [
        row(m, mode, k, *stats)
        for m, mode, case in cases
        for k, (stats, _) in case.items()
    ]
    lines = [
        START
        + " [Protocol](ACTIVATIONS.md#does-a-comparison-survive-when-the-answer-codes-change). Each held family uses eight groups of twelve prompts. Pooled combines load, total and line. All adds the switches held out as a family. Valid answers follow the requested code. Yes counts affirmative answers in that code. Right counts correct answers. Word, AB and BA require both opposite questions, out of 16 pairs per family. Letters requires both letter mappings. Both requires all three formats. Complete requires all twelve outputs per group. Each completed student panel restored the baseline answers.",
        "",
        *table(
            "File/Mode/Family/Asked/Valid/Yes/Right/Word/AB/BA/Letters/Both/Complete",
            summary,
            3,
        ),
        "Paired changes from the compact 2.98B Eight file under the same allowance.",
        "",
        *table("File/Mode/Family/Code/Before/After/Both/Gained/Lost", changes, 4),
    ]
    if tests:
        lines += [
            "Teacher retention compared with Eight. Extra counts student pairs missed by the 120B reference. The direct student answers have a shorter budget than the reference. Reserve uses the same 768-token allowance. The paired columns count only teacher successes.",
            "",
            *table(
                "File/Mode/Family/Code/Teacher/Extra/Before/After/Both/Gained/Lost/Neither",
                tests,
                4,
            ),
        ]
    lines += [
        "Direct uses at most 24 tokens. Reserve includes the work and any inserted boundary. Reported student buffers and timed calls exclude model load. Seconds cover held cases only.",
        "",
        *table("File/Mode/Tokens/MiB/Seconds", costs, 2),
        *native(),
    ]
    if v.marker(c.RESET, v.TOOLS).exists():
        import dense_report

        tool = v.stage().t
        tool.tool_checked(c.RESET)
        gold = dense_report.teacher()[1]
        base = tool.tool_checked(c.BASE)[0]
        out = []
        for m in r.MODES:
            scores, doc = tool.tool_checked(m)
            data = doc["data"]
            for k in ("search", "reading"):
                out.append(
                    row(
                        m,
                        k,
                        len(gold[k]),
                        len(scores[k]),
                        *earlier.retained(base[k], scores[k], gold[k]),
                        f"{sum(data['buffers'].values()):.2f}",
                        f"{sum(data[l]['seconds'] for l in ('first', 'second')):.2f}",
                    )
                )
        lines += [
            "Established autonomous tools and reading controls. Compare teacher successes with Eight. Buffers and time cover the two tasks together. Reload restored every trajectory.",
            "",
            *table(
                "File/Task/Teacher/Solved/Before/After/Both/Gained/Lost/Neither/MiB/Seconds",
                out,
                2,
            ),
        ]
    return lines
