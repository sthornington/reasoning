"""Separate decision preference from sensitivity to questions and evidence."""

from statistics import median

import dense_rebalance_teach as teach
from followups import row

parent = teach.parent
t = teach.t


def measure(records, questions):
    if len(records) < 3200 or len(questions) != 160:
        raise ValueError("Expected the first eight exhibits")
    margins = {}
    for i, q in enumerate(questions):
        first, copy = (records[20 * i + j] for j in (0, 10))
        if (
            first[4:] != copy[4:]
            or first[:2] != [2 * i, 0]
            or copy[:2] != [2 * i + 1, 0]
        ):
            raise ValueError("Opening depends on an unseen continuation")
        key = (q["identity"], q["step"], q["side"], q["above"])
        if key in margins:
            raise ValueError("Repeated training history")
        margins[key] = first[8] - first[9]
    wording = []
    value = []
    for i in range(8):
        for side in (-2, 2):
            for d in (-10, -1, 0, 1, 10):
                diff = margins[i, d, side, True] - margins[i, d, side, False]
                wording.append(diff if d >= 0 else -diff)
            for above in (False, True):
                diff = margins[i, 1, side, above] - margins[i, -1, side, above]
                value.append(diff if above else -diff)
    raw = list(margins.values())
    return (
        sum(v > 0 for v in raw),
        median(raw),
        sum(v > 0 for v in wording),
        median(wording),
        sum(v > 0 for v in value),
        median(value),
    )


def summary():
    active = []
    for budget in teach.deploy.exports.plan.BUDGETS:
        cap = teach.stages(budget)[0]
        active.extend((cap, k) for k in cap.FILES if cap.marker(k).is_file())
    if not active:
        return []
    control = parent.compact.f.ac
    questions = list(t.b.cases.cases())[:160]
    rows = []
    for cap, k in [
        (parent.stages()[0], parent.KEY),
        *((control, k) for k in ("peak-23", "even-23", "mean-16")),
        *active,
    ]:
        if cap.marker(k).is_file():
            x = measure(cap.checked(k)["records"], questions)
            rows.append(row(k, *(f"{v:.3f}" if i % 2 else v for i, v in enumerate(x))))
    return [
        "**Can a constant verdict conceal evidence sensitivity?** [Compare paired logit margins](ACTIVATIONS.md#does-constant-wording-hide-a-usable-choice-in-the-new-files) before further teaching on 160 training questions. Positive counts times YES scores higher than NO, regardless of other words. Wording compares opposite questions on identical evidence. Value varies a single digit from just below to just above the threshold at fixed wording. Count strict wins when the statement that should receive YES gets the larger YES minus NO score. Median differences use the same orientation.",
        "",
        "| File | Positive /160 | Median margin | Wording /80 | Median difference | Value /32 | Median difference |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def chain(catalog):
    import dense_request_report as detail
    from width_study import read

    first, complete, repeat, wrong, other = detail.sequence(catalog)
    data = catalog["runs"][t.e.STATIC][t.FIRST]["data"]
    source = read(t.e.g.h.x.h.SNAPSHOT)
    n = answers = yes = cited = solved = 0
    for name, qs in (("first", t.e.g.t.task.panel()), ("second", t.e.g.panel())):
        for q, record in zip(qs, data[name]["rows"], strict=True):
            calls = record["actions"]
            if (
                q["need"] != "both"
                or len(calls) < 2
                or tuple(calls[0][:2]) != ("facts", q["name"])
                or tuple(calls[1][:2]) != ("web", q["month"])
            ):
                continue
            n += 1
            if len(calls) < 3:
                continue
            end, v, _ = calls[2]
            if end == "answer":
                answers += 1
                word, card, value = v.split()
                yes += word == "YES"
                grounded = (
                    card == q["card"]
                    and float(value) == source[q["month"]]["magnitude"]
                )
                cited += grounded
                solved += grounded and word == detail.evidence.target(q, source)
    if n != complete:
        raise ValueError("Lost two-call problem")
    return first, complete, repeat, wrong, other, answers, yes, cited, solved


def decisions(b, panel):
    import dense_action_report as actions
    import dense_request_report as detail

    cap, fit, trial, _ = teach.stages(b)
    control = trial.prior
    if not any(control.marker(k, panel).exists() for k in cap.FILES):
        return []
    teachers = detail.contrast.teachers(panel)
    comparisons, links, totals, miss, expenses = [], [], [], [], []
    if b == 23 and panel == t.TRANSFER:
        for baseline in ("wide", "peak-23"):
            data = teach.deploy.base.checked(baseline, panel)[1]
            links.append(row(baseline, "original", *chain(data["catalog"])))
    for k in cap.FILES:
        if not control.marker(k, panel).exists():
            continue
        active = [a for a in fit.ARMS if trial.marker(k, a, panel).is_file()]
        for arm in ("cut", *active):
            cfg, data, result = (
                control.checked(k, panel)
                if arm == "cut"
                else trial.checked(k, arm, panel)
            )
            hit = detail.scores(panel, result)
            if arm == "cut":
                old = hit
            else:
                expenses.extend(detail.ref.expense(k, arm, cfg, data, panel))
            if panel == t.TRANSFER:
                links.append(row(k, arm, *chain(data["catalog"])))
            else:
                replies = data["trials"][t.FIRST]["rows"]
                invalid, verdict, cited, solved = actions.counts(replies)
                if solved != len(hit["comparisons"][0]):
                    raise ValueError("Changed split")
                comparisons.append(
                    row(
                        k,
                        arm,
                        invalid,
                        verdict,
                        cited,
                        solved,
                        len(hit["comparisons"][1]),
                    )
                )
            for key, (items, groups) in hit.items():
                before, blocks = old[key]
                totals.append(
                    row(
                        k,
                        arm,
                        key,
                        len(items),
                        len(groups),
                        len(items - before),
                        len(before - items),
                        len(groups - blocks),
                        len(blocks - groups),
                    )
                )
                for limit, scores in teachers.items():
                    gold, ref = scores[key]
                    if panel == t.BOUND:
                        gold, ref = (actions.part(v, True) for v in (gold, ref))
                    miss.append(
                        row(
                            k,
                            arm,
                            key,
                            limit,
                            len(gold),
                            len(gold - items),
                            len(ref),
                            len(ref - groups),
                        )
                    )
    lines = []
    if comparisons:
        lines.extend(
            [
                "**Do the retained channels still support a decision?** Use the last four development exhibits only. Cut is the original narrowed file. Opening learns the teacher verdict. Joint also teaches citations. Shuffle and Direct replace the verdicts while preserving citation training. Pad adds capacity alone. Restore must reproduce the original replies.",
                "",
                "| File | Rule | Invalid | Right verdict | Right citation | Both /80 | Groups /20 |",
                "|---|---|---:|---:|---:|---:|---:|",
                *comparisons,
                "",
            ]
        )
    if links:
        lines.extend(
            [
                "**What follows a successful lookup?** On 96 searches requiring both tools, count correct first requests. Both requires a correct second request. Repeat, Wrong month and Other classify the remaining second moves. For the searches with both calls correct, count answer submissions, YES replies, correct citations and complete successes.",
                "",
                "| File | Rule | First | Both | Repeat | Wrong month | Other | Answer | YES | Cited | Correct |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *links,
                "",
            ]
        )
    return [
        *lines,
        "Changes are against the same physical file before teaching. All replies are generated independently.",
        "",
        "| File | Rule | Task | Correct | Groups | Gained | Lost | Groups gained | Groups lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "Count teacher successes missed by the student at each teacher budget.",
        "",
        "| File | Rule | Task | Budget | Teacher | Lost | Teacher groups | Groups lost |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *miss,
        "",
        *detail.ref.cost_table(expenses),
    ]


def report():
    import dense_action_report as actions

    lines = summary()
    for b in teach.deploy.exports.plan.BUDGETS:
        for panel in t.PANELS:
            lines.extend(decisions(b, panel))
        lines.extend(actions.unrelated(teach.stages(b)[3]))
    return lines
