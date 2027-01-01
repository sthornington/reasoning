"""Publish aggregate measures of proposal control, independent edits and self-review."""

from collections import Counter
from statistics import median

import dense_scale_verdict_live as live
import dense_scale_verdict_trial as trial
import dense_scale_work_swap_report as earlier
from dense_channel_report import table
from followups import row

w, p, v, fit = trial.w, trial.p, trial.v, trial.fit
TITLE = "**Can we steer the proposed answer inside the student?**"
FREE = "**Did the teacher fit help during independent generation?**"
REVIEW = "**Does removing the proposed answer help the student reconsider?**"
SKILLS = ("answers", "less", "at least", "four", "twelve")


def milestones():
    for part in (p.TRAIN, p.TEST):
        yield p.marker(part)
    yield fit.READY
    yield live.runner.marker(w.WRITE, v.c.RESET)
    yield trial.marker(fit.RELOAD)
    yield trial.writer.marker(w.WRITE, fit.RELOAD)


def metrics(lines):
    return [
        len(lines),
        sum((a > 0) == s and a != 0 for a, b, c, s in lines),
        sum(b > a > c for a, b, c, s in lines),
        sum(b > 0 > c for a, b, c, s in lines),
        f"{median(abs(a) for a, b, c, s in lines):.3f}",
        f"{median(b - c for a, b, c, s in lines):.3f}",
    ]


def baseline(part):
    p.checked(part, verify=True)
    with p.marker(part).with_suffix(".bin").open("rb") as f:
        for i, _, axis, label in v.sample(part):
            rows = [p.REC.unpack(f.read(p.STRIDE)[-p.REC.size :]) for _ in p.ORDER]
            a, b, c, r = [y[axis * 2] - y[axis * 2 + 1] for y in rows]
            if a != r:
                raise ValueError("Changed response")
            yield i, (a, b, c, label in ("A", "YES"))


def probe():
    training = list(baseline(p.TRAIN))
    held = list(baseline(p.TEST))
    activity = [row("training", *metrics([a for _, a in training]))]
    for k, name in enumerate(w.PANELS):
        activity.append(row(name, *metrics([x for i, x in held if i // w.N == k])))
    activity.append(row("both panels", *metrics([a for _, a in held])))
    lines = [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-student-change-the-proposal-in-its-weights). At each prefix just before an offered symbol, steer the residual in layer 22 toward one symbol or its alternative. Match counts agreement of the original two-token preference with the generated symbol. Ordered requires a higher margin for the positive intervention than the original and a lower margin for the negative intervention. Cross requires a different winning symbol under the two changes. The last two columns are median absolute original margin and median change between interventions. Restoring the original activation restored every recorded value.",
        "",
        *table("Draw/Eligible/Match/Ordered/Cross/Margin/Swing", activity, 1),
    ]
    if not fit.READY.exists():
        return lines
    doc = fit.checked(verify=True)
    ref = doc["refs"][fit.TEACH]
    lines += [
        f"The four stored fits used {ref['parameters']:,} parameters and {ref['bytes']:,} bytes each. We kept {doc['solve'][1]} independent directions fixed during fitting. The relative squared training error of the teacher correction was {100 * doc['residual']:.2f}%. The squared response on protected inputs after storage was at most {max(r[1] for r in doc['rounding'].values()):.3g} times the squared intended response on training prefixes. These are fit checks.",
        "",
    ]
    if not trial.marker(fit.RELOAD).exists():
        return lines
    docs = {m: trial.checked(m) for m in trial.ORDER}
    if docs[fit.RELOAD]["margins"] != [a[0] for _, a in held]:
        raise ValueError("Baseline changed")
    records, uncertainty = [], []
    for name in w.PANELS:
        qs, part, target, groups = earlier.sample(name)
        if len(target["answer"]) != len(qs):
            raise ValueError("Teacher misses require explicit matching")
        truth = {i: q.answer in ("A", "YES") for i, q in enumerate(qs, part.start)}

        def correct(values, truth=truth):
            return {
                i
                for (i, _), val in zip(held, values, strict=True)
                if i in truth and val != 0 and (val > 0) == truth[i]
            }

        orig = correct(docs[fit.RELOAD]["margins"])
        guide = correct(docs[fit.TEACH]["margins"])
        cases = {
            i: (q.group, q.code, q.direction, q.side)
            for i, q in enumerate(qs, part.start)
        }
        for source, label in (
            (orig, fit.ZERO),
            (correct(docs[fit.TIE]["margins"]), fit.TIE),
            (correct(docs[fit.SHUFFLE]["margins"]), fit.SHUFFLE),
            (correct(docs[fit.MIRROR]["margins"]), fit.MIRROR),
        ):
            changes = earlier.grouped.change(
                groups,
                {cases[i] for i in source},
                {cases[i] for i in guide},
                target["answer"],
            )
            summary = earlier.grouped.describe(changes)
            uncertainty.append(row(name, label, *summary[-3:], *map(sum, changes)))
        for m, doc in docs.items():
            right = correct(doc["margins"])
            records.append(
                row(
                    name,
                    fit.ZERO if m == fit.RELOAD else m,
                    sum(i in truth for i, _ in held),
                    len(right),
                    len(right - orig),
                    len(orig - right),
                )
            )
    return [
        *lines,
        "Measured preference on the same prefixes after loading each file. Zero was reopened last and exactly restored all recorded activations and scores. A correct preference between two offered symbols need not be a correct freely generated response.",
        "",
        *table("Panel/File/Eligible/Correct/Gained/Lost", records, 2),
        "Net gains from each file to Guide, with central 95% ranges resampling whole problems. The last two columns divide the net change by task.",
        "",
        *table("Panel/From/Net/Low/High/Parcel/Inventory", uncertainty, 2),
    ]


def passes(scores, method, refs):
    a = earlier.counts(scores[method])
    for ref in refs:
        b = earlier.counts(scores[ref])
        if a[3] <= b[3] or a[1] < b[1] or a[2] < b[2]:
            return False
    return True


def differences(name, m, ref, label, values, teacher, groups):
    for k, skill in enumerate(SKILLS):
        before, after = values[ref][k], values[label][k]
        change = earlier.grouped.change(groups, before, after, teacher[k])
        delta, lo, hi = earlier.grouped.describe(change)[-3:]
        yield row(
            name, m, ref, skill, len(after - before), len(before - after), delta, lo, hi
        )


def diagnosis(diffs):
    return [
        "Paired changes from each control on teacher successes. The central 95% ranges resample whole problems within each family. The two panels supplied earlier diagnostic results.",
        "",
        *table("Panel/File/Control/Skill/Gained/Lost/Net/Low/High", diffs, 4),
    ]


def audit_rows(qs, ids, before, after):
    counts = Counter()
    for q, x, a, b, s, t in zip(
        qs,
        ids,
        before["work"],
        after["work"],
        before["rows"],
        after["rows"],
        strict=True,
    ):
        if s[0] != q.uid or t[0] != q.uid:
            raise ValueError("Mismatched trace")
        left, right = [v.eligible(q, path, x, w.KINDS) for path in (a, b)]
        kind = (
            "same"
            if a == b
            else "before symbol"
            if left and right and left[0] == right[0]
            else "other"
        )
        counts[kind, "all"] += 1
        a_ok, b_ok = [r[3] and r[1].strip().upper() == q.answer for r in (s, t)]
        if a_ok != b_ok:
            counts[kind, "gained" if b_ok else "lost"] += 1
            counts["code", q.code] += int(b_ok) - int(a_ok)
    return counts


def prefix_audit(docs):
    records = []
    labels = []
    for name in w.PANELS:
        qs, ids, _ = w.panel(name)
        offset = w.PANELS.index(name) * w.N

        def clip(doc, offset=offset):
            return {key: doc[key][offset : offset + w.N] for key in ("rows", "work")}

        for m in fit.EDITS:
            counts = audit_rows(qs, ids, clip(docs[w.ZERO]), clip(docs[m]))
            delta = 0
            for label in ("same", "before symbol", "other"):
                up, down = counts[label, "gained"], counts[label, "lost"]
                records.append(
                    row(name, m, label, counts[label, "all"], up, down, up - down)
                )
                delta += up - down
            codes = [counts["code", k] for k in ("word", "ab", "ba")]
            if sum(codes) != delta:
                raise ValueError("Unknown symbol group")
            labels.append(row(name, m, *codes))
    return [
        "Exploratory comparison with Zero. Same requires identical work. Before symbol requires differing work and an exact token match up to the last eligible proposed symbol in both histories. Other includes unmatched proposals. These groups are defined after generation and do not identify a causal pathway.",
        "",
        *table("Panel/File/Work/Count/Gained/Lost/Net", records, 3),
        "Net changes by requested answer code. AB uses A for yes. BA uses B for yes.",
        "",
        *table("Panel/File/YES or NO/AB/BA", labels, 2),
    ]


def independent():
    if not trial.writer.marker(w.WRITE, fit.RELOAD).exists():
        return []
    trial.free_check(w.WRITE, fit.RELOAD)
    docs = {
        w.ZERO: w.checked(w.WRITE, w.ZERO),
        **{m: trial.free_check(w.WRITE, m) for m in fit.EDITS},
    }
    rows, diffs = [], []
    passed = True
    for name in w.PANELS:
        qs, part, target, groups = earlier.sample(name)
        teacher = earlier.split(target)
        rows.append(row(name, "120B", *earlier.counts(teacher), "–", "–"))
        scores = {}
        refs = [m for m in docs if m != fit.TEACH]
        for m, doc in docs.items():
            answers = doc["rows"][part]
            scores[m] = earlier.hits(qs, answers, target)
            rows.append(
                row(name, m, *earlier.counts(scores[m]), *earlier.rate(answers))
            )
        passed &= passes(scores, fit.TEACH, refs)
        for m in refs:
            diffs.extend(
                differences(name, fit.TEACH, m, fit.TEACH, scores, teacher, groups)
            )
    costs = [
        row(m, f"{doc['seconds']:.2f}", f"{sum(doc['buffers'].values()):.2f}")
        for m, doc in docs.items()
    ]
    return [
        FREE
        + f" Guide {'passed' if passed else 'failed'} the independent comparison. Each file generated its own work and answer from the question with a 768-token allowance. Zero was reloaded and repeated every answer and work sequence. Four requires both instruction directions on both premises. Twelve requires all three answer codes too.",
        "",
        *table("Panel/File/Answers/Less/At least/Four/Twelve/Tokens/Limits", rows, 2),
        *diagnosis(diffs),
        *prefix_audit(docs),
        "Total generation time on both panels and reported buffers.",
        "",
        *table("File/Seconds/MiB", costs, 1),
    ]


def review():
    if not live.runner.marker(w.WRITE, v.c.RESET).is_file():
        return []
    live.checked(w.WRITE, v.c.RESET)
    rows, diffs, costs, summary = [], [], [], []
    for m in w.FILES:
        doc = live.checked(w.WRITE, m)
        for method in live.METHODS:
            costs.append(
                row(
                    m,
                    method,
                    f"{doc['pre']:.2f}",
                    f"{doc['post'][method]:.2f}",
                    f"{doc['pre'] + doc['post'][method]:.2f}",
                    f"{sum(doc['buffers'].values()):.2f}",
                )
            )
        passed = True
        for name in w.PANELS:
            qs, part, target, groups = earlier.sample(name)
            teacher = earlier.split(target)
            scores = {}
            n = sum(live.select(x[0]) is not None for x in doc["prefixes"][part])
            for method in live.METHODS:
                answers = doc["rows"][method][part]
                scores[method] = earlier.hits(qs, answers, target)
                rows.append(
                    row(
                        name,
                        m,
                        method,
                        n,
                        *earlier.counts(scores[method]),
                        *earlier.rate(answers),
                    )
                )
            refs = [live.KEEP, live.NEIGHBOR]
            passed &= passes(scores, live.DROP, refs)
            for ref in refs:
                diffs.extend(
                    differences(name, m, ref, live.DROP, scores, teacher, groups)
                )
        summary.append(f"Drop {'passed' if passed else 'failed'} for {m}.")
    return [
        REVIEW
        + " [Protocol](ACTIVATIONS.md#can-the-student-reconsider-its-own-proposed-answer). "
        + " ".join(summary)
        + " Every history was generated afresh by the student from the question alone, followed by a second request with an unchanged history, the last proposed answer removed or its neighbor removed. No answer key enters the rule. The local 120B teacher solved all 192 questions, both sets of 48 premise reversals, all 48 groups of four and 16 complete problems per panel. Zero repeated exactly after reload.",
        "",
        *table(
            "Panel/File/Rule/Triggers/Answers/Less/At least/Four/Twelve/Tokens/Limits",
            rows,
            3,
        ),
        *diagnosis(diffs),
        "Generation seconds for both panels. Each rule is charged the same first pass plus its own second request. Tokens include the discarded tail and the inserted boundary. MiB shows reported buffers.",
        "",
        *table("File/Rule/First/Second/Total/MiB", costs, 2),
    ]


def report():
    return (probe() if p.marker(p.TEST).is_file() else []) + review() + independent()
