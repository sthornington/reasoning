"""Separate repair of the reasoning signal from delivery and teacher retention."""

import random
from collections import Counter
from statistics import fmean

import dense_three_exchange_scores as prior
import dense_three_pair_trial as z
from dense_channel_report import table
from followups import row

w, t, words = z.w, z.t, prior.words
TITLE = "**Do two weak row edits work together?**"
ANCHOR = "do-two-weak-row-edits-work-together"
UNITS = ("answer", "flip", "stable", "both", "all")


def milestones():
    yield w.READY
    yield words.trial.DEST
    for p in z.PANELS:
        yield prior.ref.marker(p)
        for a in z.order(p):
            yield z.marker(p, a)


def available(p):
    order = z.order(p)
    seen = [a for a in order if z.marker(p, a).exists()]
    if seen != list(order[: len(seen)]):
        raise ValueError("Missing earlier treatment")
    return seen


def calibration():
    scores = w.checked()["scores"]
    names = {mask: a for a, mask in w.MASKS.items() if a != w.RESET}
    rows = []
    for k in w.subsets():
        counts, error = scores[k]
        rows.append(
            row(
                names.get(k, "–"),
                k or "none",
                len(k) * w.fit.W,
                *counts,
                sum(counts),
                f"{error:.4f}",
            )
        )
    return [
        "The 515 MB and 491 MB bodies start with the same comparison. The rows numbered 0 through 4 represent question direction, answer coding, mean evidence, record choice and evidence difference. The score multiplies direction by coding and by the sum of mean evidence and the product of choice and difference. We replace listed rows with the corresponding 491 MB projections previously trained to reproduce the 540 MB model. All other weights remain unchanged.",
        "",
        "Training replay counts agreement in sign with the 515 MB student on four views of 1,536 training prompts. Error is the root mean square difference in score. Labels is the unedited 491 MB baseline. Pair is the best two-row combination by training agreement and control is the runner-up. These training results select the edits. They cannot measure generalization.",
        "",
        *table(
            "Edit/Rows/Coefficients/Original/Rephrased/New request/New facts/Agreement/Error",
            rows,
            2,
        ),
    ]


def geometry(qs, raw, trace):
    measure = prior.audit.prior.earlier
    records = prior.audit.prior.paired.bridge.decode(qs, raw)
    signals = measure.gate.signs(qs, trace)
    inferred = [
        [q.uid, sign, 1, True, None] for q, sign in zip(qs, signals, strict=True)
    ]
    internal = words.measure(qs, inferred)[0]
    hits = words.measure(qs, records)[0]
    idx = words.data.prior.pairs(qs)
    aligned, other = [], []
    for key, i in idx.items():
        family, n, a, b, query, rule, code = key
        if trace[i] == 0:
            raise ValueError("Zero comparison has no signed prediction")
        if (a, b)[query]:
            continue
        j = idx[family, n, a ^ (1 - query), b ^ query, query, rule, code]
        k = idx[family, n, a ^ query, b ^ (1 - query), query, rule, code]
        if qs[i].answer == qs[j].answer or qs[i].answer != qs[k].answer:
            raise ValueError("Premise alignment changed")
        direction = 1 if qs[i].answer in ("YES", "A") else -1
        aligned.append((trace[i] - trace[j]) * direction)
    # Compare both edges along the irrelevant axis, once per edge.
    for (family, n, a, b, query, rule, code), i in idx.items():
        if (a, b)[1 - query]:
            continue
        k = idx[family, n, a ^ query, b ^ (1 - query), query, rule, code]
        other.append(abs(trace[i] - trace[k]))
    if len(aligned) != 768 or len(other) != len(aligned):
        raise ValueError("Incomplete edges")
    physical = [text for _, text, *_ in records]
    diagnostics = (
        sum(measure.response(q, s) == 1 for q, s in zip(qs, signals, strict=True)),
        sum(s != text for s, text in zip(signals, physical, strict=True)),
        sum(
            measure.response(q, text) == 0 for q, text in zip(qs, physical, strict=True)
        ),
        len(internal["answer"]),
        len(internal["flip"]),
        sum(d > 0 for d in aligned),
        f"{fmean(aligned):.4f}",
        f"{fmean(other):.4f}",
        len(hits["answer"]),
        len(hits["flip"]),
    )
    return hits, diagnostics


def interaction(successes, families, rounds=2000):
    """Bootstrap whole worlds within family, retaining all repeated observations."""
    coeffs = {w.PAIR: 1, w.BASE: 1, w.RULE: -1, w.VALUE: -1}
    effects = Counter()
    for a, sign in coeffs.items():
        for k in successes[a]:
            if k[0] not in families or k[1] not in range(8):
                raise ValueError("Unexpected world")
            effects[k[:2]] += sign
    groups = [[effects[f, i] for i in range(8)] for f in families]
    rng = random.Random(521702)
    samples = sorted(
        sum(sum(rng.choices(g, k=8)) for g in groups) for _ in range(rounds)
    )
    return sum(effects.values()), samples[rounds // 40], samples[-1 - rounds // 40]


def logic():
    diagnostics, cost, results, contrasts = [], [], {}, []
    parents, transfer = {}, []
    for p in t.LOGIC[:2]:
        arms = available(p)
        if not arms:
            continue
        qs = words.data.questions()[words.data.section(p)]
        refs = {k: v[p] for k, v in words.teachers().items()}
        hits = {}
        if prior.ref.marker(p).exists():
            raw, trace, *_ = prior.replies(p, prior.ref.SOURCE)
            parents[p], diag = geometry(qs, raw, trace)
            diagnostics.append(row(p, "515 MB", *diag))
        for a in arms:
            raw, trace, sec, rss = z.checked(p, a)
            if a == w.RESET:
                continue
            hits[a], diag = geometry(qs, raw, trace)
            diagnostics.append(row(p, a, *diag))
            stage = z.stage(p)
            n = len(qs) + len(stage.t.b.d.source.repeats(len(qs)))
            cfg = stage.config(p, a)["original"]["model"]
            _, device, _ = stage.buffers(p, a)
            cost.append(
                row(
                    p,
                    a,
                    cfg["parameters"],
                    cfg["bytes"] + w.head(z.C, a).stat().st_size,
                    f"{device:.1f}",
                    f"{rss:.1f}",
                    f"{1000 * sec / n:.2f}",
                )
            )
        results[p] = refs, hits
    if not results:
        return []
    if len(results) == 2:
        first, second = results.values()
        if len(parents) == 2:
            parents["Both wordings"] = words.joint(*parents.values())
        results["Both wordings"] = tuple(
            {k: words.joint(x[k], y[k]) for k in x if k in y}
            for x, y in zip(first, second, strict=True)
        )
    rows = []
    for p, (refs, hits) in results.items():
        if p in parents:
            families = words.data.prior.panel.FAMILIES
            for key, kind in [("answer", k) for k in families] + [
                (k, "all") for k in UNITS
            ]:

                def pick(scores, unit=key, family=kind):
                    return {
                        i for i in scores[unit] if family == "all" or i[0] == family
                    }

                large, target = pick(parents[p]), pick(refs["direct"])
                for a, current in hits.items():
                    now = pick(current)
                    transfer.append(
                        row(
                            p,
                            key,
                            kind,
                            a,
                            len(large),
                            len(now),
                            len(large - now),
                            len(now - large),
                            len(target & large),
                            len(target & large & now),
                            len((target & now) - large),
                        )
                    )
        for mode, teacher in refs.items():
            for key in UNITS:
                before = hits[w.BASE][key]
                for a, current in hits.items():
                    rows.append(
                        row(
                            p,
                            mode,
                            key,
                            a,
                            *prior.retention(before, current[key], teacher[key]),
                        )
                    )
                if w.VALUE in hits:
                    sets = {a: v[key] & teacher[key] for a, v in hits.items()}
                    contrasts.append(
                        row(
                            p,
                            mode,
                            key,
                            *interaction(sets, words.data.prior.panel.FAMILIES),
                        )
                    )
    return [
        "Each wording contains 1,536 unaided replies on 32 worlds. Yes counts signals favoring the affirmative answer after accounting for the answer code. Changed counts replies differing from the predicted symbol. Invalid counts replies outside the requested code. Signal and Signal pairs count correct internal decisions. For the 768 pairs requiring reversal, Ordered counts scores moving in the right direction, even if both stay on one side of zero. Shift is the mean signed change toward the right answer. Noise is the mean absolute change on 768 irrelevant edges. Output and Pairs require generated answers.",
        "",
        *table(
            "Wording/Edit/Yes/Changed/Invalid/Signal/Signal pairs/Ordered/Shift/Noise/Output/Pairs",
            diagnostics,
            2,
        ),
        "Kept and Missed refer to successes of the indicated 120B teacher. Shared lost and Teacher gains compare retention with the unedited 491 MB file. Lost and Gained use all successes of that file. Flip and stable require both sides of a relevant or irrelevant change. Both requires the two kinds of pairs in both question directions. All also requires all three answer codes. Both wordings requires the same successes in both.",
        "",
        *table(
            "Wording/Teacher/Unit/Edit/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
            rows,
            4,
        ),
        *(
            [
                "Direct comparison with the 515 MB student. Shared counts successes of both the larger student and the direct 120B teacher. Retained counts those same successes after compression. Additional counts new teacher successes missed by the larger student.",
                "",
                *table(
                    "Wording/Unit/Family/Edit/515 MB/491 MB/Lost/Gained/Shared/Retained/Additional",
                    transfer,
                    4,
                ),
            ]
            if transfer
            else []
        ),
        *(
            [
                "Interaction in retained teacher successes equals pair plus baseline minus both single edits. Intervals are exploratory 95% percentiles of 2,000 resamples of worlds within family.",
                "",
                *table("Wording/Teacher/Unit/Interaction/Low/High", contrasts, 3),
            ]
            if contrasts
            else []
        ),
        "Parameters include the body and adapter. Bytes include the decision module too. Device counts logged CUDA buffers and peak RSS measures host process memory. Timings include repeated requests. The two memory numbers can overlap on this machine.",
        "",
        *table(
            "Wording/Edit/Parameters/Bytes/Device MiB/Peak RSS MiB/ms per reply",
            cost,
            2,
        ),
    ]


def sessions():
    from dense_report import teacher

    p = z.TOOLS
    arms = available(p)
    if not arms:
        return []
    refs = teacher()
    rows, ret = [], []
    for a in arms:
        raw, _, doc, sec, _ = z.checked(p, a)
        if a == w.RESET:
            continue
        events, needs = prior.sessions(z.stage(p), doc, raw)
        if a == w.BASE:
            original, before = needs, events
        if needs != original:
            raise ValueError("Unmatched tool cases")
        rows.append(row(a, *(len(v) for v in events.values()), f"{sec:.2f}"))
        for name, target in zip(("direct", "deliberating"), refs, strict=True):
            for label, key in (("search", "minimal"), ("reading", "reading")):
                ret.append(
                    row(
                        a,
                        name,
                        label,
                        *prior.retention(before[key], events[key], target[label]),
                    )
                )
    return [
        "Autonomous lookups on frozen sources. Of 240 sessions, 192 require a search and 48 supply all records. Minimal requires both the correct sequence and a grounded answer. Unneeded counts reading controls with an extra request. The students and direct teacher get 24 tokens per action. The deliberating teacher gets 768.",
        "",
        *table(
            "Edit/First/Sufficient/Grounded/Minimal/Reading/Unneeded/Seconds", rows, 1
        ),
        *table(
            "Edit/Teacher/Task/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
            ret,
            3,
        ),
    ]


def independent():
    p = t.LOGIC[-1]
    arms = available(p)
    if not arms:
        return []
    data = t.m.old.sessions.logic.fresh
    qs = data.questions()
    audit = prior.audit
    teacher = [
        [q.uid, text.strip() if done else "", n, done, data.panel.t.DIRECT]
        for q, (_, text, n, done) in zip(
            qs, data.reference().checked()["rows"], strict=True
        )
    ]

    def score(items):
        return audit.prior.transfer.prev.score.score(qs, items, data.panel.FAMILIES)[1]

    target = score(teacher)
    rows = []
    for a in arms:
        records = z.checked(p, a)[0]
        if a == w.RESET:
            continue
        now = score(audit.prior.transfer.prev.direct.score.bridge.decode(qs, records))
        if a == w.BASE:
            before = now
        for unit in target:
            rows.append(
                row(a, unit, *prior.retention(before[unit], now[unit], target[unit]))
            )
    return [
        "The 1,152-question replication uses different tasks with one record. Comparison with the direct 120B teacher.",
        "",
        *table(
            "Edit/Unit/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
            rows,
            2,
        ),
    ]


def report():
    if not w.READY.exists():
        return []
    notes = [
        p + (" rollback verified." if w.RESET in available(p) else " rollback pending.")
        for p in z.PANELS
        if available(p)
    ]
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        *calibration(),
        " ".join(notes) or "Generation pending.",
        "",
        *logic(),
        *sessions(),
        *independent(),
    ]
