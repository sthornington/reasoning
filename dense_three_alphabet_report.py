"""Audit generation separately from the unchanged comparison and protected commands."""

import dense_three_alphabet_tools as tools
import dense_three_readapt_report as prev
import dense_three_sketch_report as transfer
from dense_channel_report import table
from followups import row

study = tools.trial
fit, prior, cap = study.fit, study.prior, study.cap
paired, earlier = prev.paired, prev.earlier
TITLE = "**Can the smaller student learn which alphabet to use?**"
ANCHOR = "can-the-smaller-student-learn-which-alphabet-to-use"
WIDER = ("565 MB", "540 MB")


def milestones():
    for c in cap.CUTS:
        yield fit.marker(c)
        for p in study.PANELS:
            yield study.marker(c, p)
        yield tools.marker(c)


def summary(c):
    v = fit.checked(c)
    meta = cap.export.checked()["files"][c]
    head = fit.head(c, fit.ROUTE).stat().st_size
    return [
        f"**{c}** has {meta['parameters']:,} body and adapter parameters. Including the {head:,}-byte comparison and residual, deployment takes {head + meta['bytes']:,} bytes. Each treatment adds 11,264 coefficients in 45,056 bytes. With whole scenarios held out, format predictions agreed with the request under all four training descriptions for {v['held'][0]} of 512 word requests and {v['held'][1]} of 1,024 letter requests. The largest absolute projected value on the 96 protected command histories was {v['drift']:.2e}.",
        "",
    ]


def names(qs, raw):
    """Count only completed replies. Keep the original independent scoring unchanged."""
    allowed = wrong = other = 0
    for q, (ids, text) in zip(qs, raw, strict=True):
        token = text.strip().upper() if ids[-1] == 2 else ""
        pair = ("YES", "NO") if q.code == "word" else ("A", "B")
        if token in pair:
            allowed += 1
        elif token in ("YES", "NO", "A", "B"):
            wrong += 1
        else:
            other += 1
    return allowed, wrong, other


def openings(qs, raw):
    """On incomplete or malformed replies count actual first tokens, with no credit."""
    ids_by_name = fit.boundary.LABELS
    first = right = wrong = neither = 0
    for q, (ids, text) in zip(qs, raw, strict=True):
        pair = ("YES", "NO") if q.code == "word" else ("A", "B")
        exact = ids[0] == ids_by_name[q.answer]
        first += int(exact)
        if ids[-1] == 2 and text.strip().upper() in pair:
            continue
        if exact:
            right += 1
        elif ids[0] in {ids_by_name[k] for k in pair}:
            wrong += 1
        else:
            neither += 1
    return first, right, wrong, neither


def speed(p, a, z, sec, rss, n):
    count = n + len(z.t.b.d.source.repeats(n))
    return row(
        p,
        a,
        *(f"{x:.2f}" for x in z.buffers(p, a)),
        f"{rss:.1f}",
        f"{1000 * sec / count:.2f}",
    )


def generated(c, panels, runtime):
    scores, diagnosis = {}, []
    starts = []
    previous = cap.CUTS[0]
    smaller = c != previous and all(study.marker(previous, p).exists() for p in panels)
    comparisons = (*WIDER, "515 MB repaired") if smaller else WIDER
    refs = paired.words.teachers()
    for p in panels:
        study.verify(c, p)
        qs = paired.words.data.questions()[paired.words.data.section(p)]
        runs = scores[p] = {}
        if smaller:
            study.verify(previous, p)
            raw, h, *_ = study.stage(previous, p).checked(p, fit.ROUTE)
            runs["515 MB repaired"] = earlier.assess(qs, raw, h)
        for name, cut in zip(WIDER, fit.old.old.CUTS, strict=True):
            z = study.physical.original.stage(p, cut)
            raw, h, *_ = z.checked(p, fit.old.old.ONLY)
            runs[name] = earlier.assess(qs, raw, h)
        z = study.stage(c, p)
        for a in fit.ORDER[:-1]:
            raw, h, sec, rss = z.checked(p, a)
            hit = runs[a] = earlier.assess(qs, raw, h)
            starts.append(row(p, a, *openings(qs, raw)))
            diagnosis.append(
                row(
                    p,
                    a,
                    *names(qs, raw),
                    len(hit["invalid"]),
                    len(hit["sign"]),
                    len(hit["answer"]),
                    *prev.breakdown(hit, refs["direct"][p]["answer"]),
                )
            )
            runtime.append(speed(p, a, z, sec, rss, len(qs)))
    if len(panels) == 2:
        scores[earlier.JOINT] = paired.combine(scores, panels)
    out = [
        "Zero reproduced the earlier aligned reader on each reported panel. Every comparison trace matched across all five conditions and rollback reproduced all replies. Format counts completed single answers ignoring case and surrounding whitespace. Invalid and Right use the original scorer. Sign supplies the expected alphabet for diagnosis only. The final four columns partition short-budget teacher successes.",
        "",
        *table(
            "Panel/Write/Requested/Other alphabet/Other/Invalid/Sign/Right/Shared/Sign miss/Invalid after sign/Wrong after sign",
            diagnosis,
            2,
        ),
        "First correct counts exact first-token matches on every input. The three remaining columns divide malformed or incomplete replies by their opening token. A correct start earns no credit on its own.",
        "",
        *table(
            "Panel/Write/First correct/Correct then invalid/Wrong then invalid/Other opening",
            starts,
            2,
        ),
        "The 565 MB and 540 MB references use their original five-row files without this intervention. The 515 MB repaired reference includes its own learned format correction. Paired requires both phrasings. Flip needs both answers when evidence changes. Stable needs both answers when only irrelevant evidence changes. Both requires all eight decisions. All requires all three response codes. Before and After count teacher successes retained. Gained and Lost count changes on those successes. Low and High give exploratory 95% intervals from 4,000 within-task scenario resamples.",
        "",
    ]
    for budget, ref in refs.items():
        rows = []
        for p, runs in scores.items():
            for a in (fit.BASE, fit.BOTH, fit.SWAP, *comparisons):
                for unit in paired.words.UNITS:
                    tasks = (
                        fit.old.old.TASKS
                        if (
                            p == earlier.JOINT
                            and a == fit.BASE
                            and unit in ("answer", "both")
                        )
                        else ("total",)
                    )
                    for task in tasks:
                        earlier.compare(rows, p, task, unit, a, fit.ROUTE, runs, ref)
        out.extend([f"Teacher budget {budget}", "", *earlier.comparison_table(rows)])
    return out


def retention(before, after, target):
    shared = after & target
    return (
        len(after),
        len(target),
        len(shared),
        len(target - after),
        len(shared - before),
        len((target & before) - after),
    )


def independent(c, runtime):
    p = study.REPLAY
    study.verify(c, p)
    z = study.stage(c, p)
    data = study.fresh
    qs = data.questions()
    ref = [
        [q.uid, text.strip() if done else "", n, done, data.panel.t.DIRECT]
        for q, (_, text, n, done) in zip(
            qs, data.reference().checked()["rows"], strict=True
        )
    ]
    samples, formats = {}, []
    for a in fit.ORDER[:-1]:
        raw, h, sec, rss = z.checked(p, a)
        samples[a] = transfer.prev.direct.score.bridge.decode(qs, raw)
        signs = earlier.gate.signs(qs, h)
        count = sum(s == q.answer for q, s in zip(qs, signs, strict=True))
        formats.append(row(a, *names(qs, raw), count))
        runtime.append(speed(p, a, z, sec, rss, len(qs)))
    rows = []
    for family in ("total", *data.panel.FAMILIES):
        kinds = data.panel.FAMILIES if family == "total" else (family,)

        def measure(records, kinds=kinds):
            return transfer.prev.score.score(qs, records, kinds)[1]

        teacher = measure(ref)
        before = measure(samples[fit.BASE])
        for a, records in samples.items():
            for unit, hits in measure(records).items():
                if family == "total" or unit == "answer":
                    rows.append(
                        row(
                            family,
                            unit,
                            a,
                            *retention(before[unit], hits, teacher[unit]),
                        )
                    )
    return [
        "**Single-record transfer.** These 1,152 prompts differ from the two-record training design. The same projections and controls ran without refitting. Every comparison trace and rollback passed. Reversal requires both states. Both also requires both directions. Complete includes all response codes. Gains and losses are relative to Zero on direct teacher successes.",
        "",
        *table("Write/Requested/Other alphabet/Other/Sign", formats, 1),
        *table("Task/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost", rows, 3),
    ]


def actions(doc, labels):
    from collections import Counter

    counts = Counter(
        case["actions"][0][0] for key in labels for case in doc[key]["rows"]
    )
    return [
        counts["web"],
        counts["facts"],
        counts["invalid"],
        sum(n for k, n in counts.items() if k not in ("web", "facts", "invalid")),
    ]


def evidence(c):
    z = tools.stage(c)
    z.checked(fit.RESET)
    teacher = study.parent.prior.control.logic.native.study.previous.route.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    before = z.checked(fit.BASE)[0]
    rows, first = [], []
    for a in tools.ORDER[:-1]:
        hits, _, doc, *_ = z.checked(a)
        first.append(row(a, *actions(doc, [k for k, _ in z.s.PANELS])))
        for k in ("search", "reading"):
            if teacher[k] is None:
                raise ValueError("Missing reference sessions")
            rows.append(row(k, a, *retention(before[k], hits[k], teacher[k])))
    return [
        "**Search and reading.** The same weights ran complete evidence sessions and matched reading controls with the existing search interface. Restoration reproduced both histories and replies. Gains and losses use the same direct teacher successes as Zero.",
        "",
        *table("Task/Write/Right/Teacher/Kept/Missed/Gained/Lost", rows, 2),
        "First actions across both panels. A valid call can still request the wrong evidence.",
        "",
        *table("Write/Web/Facts/Invalid/Other parsed action", first, 1),
    ]


def report():
    cuts = [c for c in cap.CUTS if fit.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Requested uses two learned projections of block 13 to raise both signs for the predicted format. Common boosts both alphabets equally. Opposite swaps their output directions. Zero disables the residual. First-token generation uses the ordinary vocabulary. The existing comparison and tool mechanism remain fixed. These are development sets. The earlier errors informed the design.",
        "",
    ]
    for c in cuts:
        runtime = []
        out.extend(summary(c))
        ready = [p for p in prior.PANELS if study.marker(c, p).exists()]
        if ready:
            out.extend(generated(c, ready, runtime))
        if study.marker(c, study.REPLAY).exists():
            out.extend(independent(c, runtime))
        if runtime:
            out.extend(
                [
                    "Runtime memory is in MiB. Milliseconds per input include traces and repeats.",
                    "",
                    *table("Panel/Write/KV/Device/Buffers/RSS/ms", runtime, 2),
                ]
            )
        if tools.marker(c).exists():
            out.extend(evidence(c))
    return out
