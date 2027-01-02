"""Test a learned stop contrast under normal autonomous decoding and independent reasoning."""

import dense_three_exchange_scores as metrics
import dense_three_key_stop_report as audit
import dense_three_key_stop_trial as z
from dense_channel_report import table
from followups import row

s, fit = z.s, z.fit
TITLE = "**Can one learned contrast repair tool requests?**"
ANCHOR = "can-one-learned-contrast-repair-tool-requests"


def milestones():
    yield fit.READY
    yield metrics.words.trial.DEST
    for p in z.PANELS:
        for a in z.ORDER:
            yield z.marker(p, a)


def available(p):
    names = [a for a in z.ORDER if z.marker(p, a).is_file()]
    if names != list(z.ORDER[: len(names)]):
        raise ValueError("Missing earlier arm")
    return names


def calibration():
    doc = fit.checked()
    rows = [
        row(a, *doc["held"][a][:3], f"{doc['held'][a][3]:.4f}") for a in z.ORDER[:-1]
    ]
    return [
        "Initial uses all five repaired reasoning rows. Align matches the 515 MB student's difference between copying a second key token and stopping. Targets learns from the correct training action. Reverse applies the opposite of Align. Each edit adds one vector to the copy row and subtracts it from the stop row. The sum of the two scores stays fixed to rounding precision. Generation uses the ordinary decoder with no length intervention.",
        "",
        "Training checks use four separate fits with six subjects withheld per fold. On 48 supplied prefix states the next operation should be copy in 32 and stop in 16. Margin counts the correct sign of the difference. Error measures root mean square disagreement with the 515 MB score difference. These measures cannot establish action quality after generation.",
        "",
        *table("Edit/Copy/Stop/Margin/Error", rows, 1),
    ]


def opening(cases, records):
    if len(cases) != s.N or len(records) != s.N:
        raise ValueError("Incomplete first requests")
    return {
        i
        for i, (_, need, key, _) in enumerate(cases)
        if need in ("catalog", "both")
        and records[i][0][-1] == 2
        and records[i][1].split() == ["FACT", key]
    }


def firsts(module, a):
    records = []
    for name, bench in module.s.PANELS:
        records.extend(
            module.collect(module.batches(a, name, 0), len(bench.panel()))[1]
        )
    return records


def sessions():
    from dense_report import teacher

    arms = available(z.TOOLS)
    if not arms:
        return []
    stage = z.stage.stage(z.TOOLS)
    base, labels, before = s.cases(s.BIG)
    inputs, conditions, original = s.cases(s.SMALL)
    if conditions != labels or inputs != base:
        raise ValueError("Unmatched opening controls")
    source = [v for _, v in before]
    parent = [v for _, v in original]
    larger, smaller = opening(labels, source), opening(labels, parent)
    missing = {
        i for i in larger - smaller if audit.shortfall(source[i][0], parent[i][0])
    }
    references = teacher()
    actions, detail, ret = [], [], []
    for a in arms:
        hits, _, doc, sec, _ = z.checked(z.TOOLS, a)
        if a == fit.RESET:
            continue
        events, needs = metrics.sessions(stage, doc, hits)
        if a == fit.BASE:
            previous = events
            kinds = needs
        if kinds != needs:
            raise ValueError("Mismatched tasks")
        first = firsts(stage, a)
        if a == fit.BASE and first != parent:
            raise ValueError("Mismatched first-turn replay")
        got = opening(labels, first)
        if len(got) != sum(needs[i] in ("both", "catalog") for i in events["first"]):
            raise ValueError("Parsed first action mismatch")
        changed = {
            i for i, (x, y) in enumerate(zip(parent, first, strict=True)) if x != y
        }
        extra = sum(labels[i][1] in ("web", "read") for i in changed)
        actions.append(
            row(
                a,
                len(got),
                len(smaller - got),
                len(got - smaller),
                len(larger & got),
                len(missing),
                len(got & missing),
                extra,
                *(len(q) for q in events.values()),
                f"{sec:.2f}",
            )
        )
        for mode, ref in zip(("direct", "deliberating"), references, strict=True):
            for task, key in (("search", "minimal"), ("reading", "reading")):
                ret.append(
                    row(
                        a,
                        mode,
                        task,
                        *metrics.retention(previous[key], events[key], ref[task]),
                    )
                )
        for use in ("catalog", "web", "both"):
            mask = {k for k, v in needs.items() if v == use}
            detail.append(
                row(
                    a,
                    use,
                    len(mask),
                    *(
                        len(events[k] & mask)
                        for k in ("first", "sufficient", "minimal")
                    ),
                    len((previous["minimal"] - events["minimal"]) & mask),
                    len((events["minimal"] - previous["minimal"]) & mask),
                )
            )
    return [
        "First-turn and end-to-end generation on the 240 frozen sessions. Catalog counts correct catalog openings out of 144. Lost and Gained compare those openings against Initial. Shared counts correct openings shared with the 515 MB student. Recovered counts repaired incomplete prefixes among the larger student's successes. Other changed counts first replies that changed outside catalog tasks. First, Sufficient, Grounded and Minimal use the 192 search tasks. Reading and Unneeded use the 48 supplied-record controls. Seconds cover generation.",
        "",
        *table(
            "Edit/Catalog/Lost/Gained/Shared/Incomplete/Recovered/Other changed/First/Sufficient/Grounded/Minimal/Reading/Unneeded/Seconds",
            actions,
            1,
        ),
        *table("Edit/Required/Count/First/Sufficient/Minimal/Lost/Gained", detail, 2),
        "Retention of exact teacher successes. Direct allows 24 tokens per action, as for the students. Deliberating allows 768. Minimal search requires the full sequence of necessary requests and a grounded answer. Reading requires a correct reply without extra calls. Shared lost and Teacher gains restrict the comparison with Initial to teacher successes.",
        "",
        *table(
            "Edit/Teacher/Task/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
            ret,
            3,
        ),
    ]


def logic():
    arms = available(z.LOGIC)
    if not arms:
        return []
    words = metrics.words
    qs = words.data.questions()[words.data.section(z.LOGIC)]
    refs = words.teachers()
    rows = []
    for a in arms:
        raw, trace, sec, rss = z.checked(z.LOGIC, a)
        if a == fit.RESET:
            continue
        sets = metrics.audit.prior.earlier.assess(qs, raw, trace)
        if a == fit.BASE:
            before, records = sets, raw
        same = sum(x == y for x, y in zip(records, raw, strict=True))
        for mode, goals in refs.items():
            for key in ("answer", "flip", "stable", "both", "all"):
                rows.append(
                    row(
                        a,
                        mode,
                        key,
                        same,
                        *metrics.retention(before[key], sets[key], goals[z.LOGIC][key]),
                        f"{sec:.2f}",
                        f"{rss:.1f}",
                    )
                )
    return [
        "Unaided checks use 1,536 replies under the first wording. Identical counts equal token histories across all questions. Pair and group scores are checked separately. Timing and peak process memory include repeat checks.",
        "",
        *table(
            "Edit/Teacher/Unit/Identical/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained/Seconds/RSS MiB",
            rows,
            3,
        ),
    ]


def report():
    if not fit.READY.exists():
        return []
    state = " ".join(
        p
        + (" rollback verified." if fit.RESET in available(p) else " rollback pending.")
        for p in z.PANELS
    )
    body = fit.s.w.fit.cap.runner().deployment(fit.C)[1]
    size = body["bytes"] + fit.head(fit.C, fit.BASE).stat().st_size
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        f"Each deployment uses {size:,} bytes with {body['parameters']:,} body and adapter parameters. {state}",
        "",
        *calibration(),
        *sessions(),
        *logic(),
    ]
