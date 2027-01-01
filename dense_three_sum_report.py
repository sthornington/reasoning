"""Require correct reversals under two independent changes to the same comparison."""

import dense_three_budget_report as budget
import dense_three_sum_trial as trial
import dense_three_transport_report as measured
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit, cases = trial.fit, trial.cases
stock = budget.stock
TITLE = "**Can the student follow the amount removed as well as the cutoff?**"
ANCHOR = "can-the-student-follow-the-amount-removed-as-well-as-the-cutoff"


def milestones():
    yield fit.READY
    yield cases.READY
    yield cases.DEST
    yield stock.DEST
    for panel in trial.PANELS:
        yield trial.marker(panel, fit.RESET)


def measure(qs, original, shifted):
    lookup = {q.uid: i for i, q in enumerate(qs)}
    if len(lookup) != len(qs):
        raise ValueError("Duplicate comparison")
    old = measured.correct(qs, original)
    new = measured.correct(qs, shifted)
    outer = {i for i, q in enumerate(qs) if q.limit != 1}
    pairs = {
        i: lookup[q._replace(limit=2).uid] for i, q in enumerate(qs) if q.limit == 0
    }
    if len(pairs) * 2 != len(outer) or any(
        qs[i].answer == qs[j].answer for i, j in pairs.items()
    ):
        raise ValueError("Expected opposite answers")

    def complete(hit):
        return {i for i, j in pairs.items() if i in hit and j in hit}

    a, b = complete(old), complete(new)
    return (len(old & outer), len(new & outer), len(a), len(b), len(a & b)), {
        "cutoff": a,
        "removal": b,
        "both": a & b,
    }


def comparisons(qs, outputs):
    rows, delta, retention = [], [], []
    hits = {}
    ref = budget.stock_report.pairs.TEACHER
    for name, (old, new) in outputs.items():
        summary, hits[name] = measure(qs, old, new)
        rows.append(row(name, *summary))
    for name, counts in hits.items():
        if name == ref:
            continue
        for unit, now in counts.items():
            before = hits[fit.LONG][unit]
            delta.append(row(name, unit, *measured.relative(qs, before, now)))
            if ref in hits:
                goal = hits[ref][unit]
                keep = goal & now
                retention.append(
                    row(
                        name,
                        unit,
                        len(goal),
                        len(keep),
                        len(goal - keep),
                        len(keep - before),
                        len((before & goal) - keep),
                    )
                )
    lines = [
        "Generated replies on the diagnostic questions. Original and Shifted count correct endpoints out of 768. Cutoff and Removal require both answers on each of 384 opposite-answer pairs. Both requires all four answers. The 384 repeated middle questions serve only as reproducibility checks.",
        "",
        *table("File/Original/Shifted/Cutoff/Removal/Both", rows, 1),
        "Paired changes from Thought. Low and High are the middle 95% of net changes resampling eight entire scenarios. Better and Worse count scenarios.",
        "",
        *table("File/Unit/Gained/Lost/Net/Low/High/Better/Worse", delta, 2),
    ]
    if retention:
        lines.extend(
            [
                "Conservation of the direct 120B teacher’s successful pairs with the same 24-token limit. Changes compare with Thought within each teacher subset.",
                "",
                *table("File/Unit/Teacher/Kept/Missed/Gained/Lost", retention, 2),
            ]
        )
    return lines


def evaluation():
    lines, runtime = [], []
    for panel in (trial.KNOWN, trial.CHANGED, trial.STOCK):
        if not trial.marker(panel, fit.RESET).is_file():
            continue
        trial.actual(panel, fit.RESET)
        costs = isolated(budget.costs)
        costs.trial = trial.stage(panel)
        costs.gain = costs.trial.gain
        for arm in trial.order(panel)[:-1]:
            records, _, sec, rss = trial.actual(panel, arm)
            runtime.append(costs.cost(panel, arm, sec, rss, len(records)))
    if trial.marker(trial.CHANGED, fit.RESET).is_file():
        ids = trial.first.data.indices("inventory")

        def select(text):
            return [text[i] for i in ids]

        outputs = {}
        if cases.DEST.is_file():
            earlier = trial.first.data.trial.fresh.reference().checked()
            moved = cases.reference().checked()
            outputs[budget.stock_report.pairs.TEACHER] = (
                select(budget.replies(earlier["rows"])),
                budget.replies(moved["rows"]),
            )
        for arm in fit.ORDER[:-1]:
            original = measured.gate.answers(trial.actual(trial.KNOWN, arm)[0])
            shifted = measured.gate.answers(trial.actual(trial.CHANGED, arm)[0])
            outputs[arm] = (select(original), shifted)
        lines.extend(comparisons(cases.original(False), outputs))
    if trial.marker(trial.STOCK, fit.RESET).is_file():
        results = {}
        if stock.DEST.is_file():
            results[budget.stock_report.pairs.TEACHER] = (
                budget.replies(stock.reference().checked()["rows"]),
                None,
            )
        for arm in fit.ORDER[:-1]:
            records, h = trial.actual(trial.STOCK, arm)[:2]
            results[arm] = (measured.gate.answers(records), h)
        lines.extend(budget.stock_report.assess(stock.questions(), results))
    if runtime:
        lines.extend(budget.costs.cost_table(runtime))
    if trial.marker(trial.TOOLS, fit.RESET).is_file():
        r = isolated(budget.costs)
        r.trial = trial.stage(trial.TOOLS)
        r.gain = r.trial.gain
        lines.extend(r.tools())
    return lines


def report():
    if not fit.READY.is_file():
        return []
    stats = fit.checked()["stats"]
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Training only. Fix the comparison cutoff and move its change into the quantity removed. Moved keeps the equivalent teacher answer. Middle-only ignores the removal change. Reversed swaps the endpoint targets. Each edit changes four rows and keeps the same training weight.",
        "",
        "Guard is the maximum projection change on protected commands. After measures continuation drift. Difference measures disagreement of the two equivalent signals. Both use root mean squares. The final three columns count internal signs agreeing with the deliberated teacher out of 1,152 per presentation.",
        "",
        *table(
            "File/Guard/After/Difference/Parcel/Original/Shifted",
            [
                row(arm, *(f"{v:.5f}" for v in stats[arm][:3]), *stats[arm][3:])
                for arm in fit.EDITS
            ],
            1,
        ),
        *evaluation(),
    ]
