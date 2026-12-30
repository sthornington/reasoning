"""Link selective edits to teacher successes gained or lost by the full exchange."""

import dense_finish_report as r
import dense_shield13_trial as t
from followups import row

f, m, p, a, u, v = t.f, t.m, t.p, t.a, t.u, t.v


def local(layouts):
    errors, actions = [], []
    for k in layouts:
        data = f.checked(k)
        for arm in m.ARMS:
            values = data["errors"][arm]
            errors.append(
                row(k, arm, *(f"{z:.7f}" for z in (*values, m.weighted(values))))
            )
        if not t.marker(k).exists():
            continue
        dual = p.checked(k, u.REPEAT)[p.EDIT]
        high = t.e.checked(k)[t.e.HIGH]["scores"]
        for arm, scores in {"dual": dual, "high": high, **t.checked(k)}.items():
            actions.append(
                row(k, arm, *r.movement(scores, dual), *r.performance(scores, u.REPEAT))
            )
    lines = [
        "### Can four rows change search behavior selectively?",
        "",
        "The [layer 13 protocol](ACTIVATIONS.md#can-we-restore-the-search-response-at-layer-13-selectively) starts with Dual and targets the full layer exchange (High) on search histories. Joint also targets zero change on reasoning and game histories. No-play gives the games' weight to reasoning. Tools uses search only. Scaled shrinks the full exchange to the same weight change norm as Joint within 0.1%. Every file retains its original size and rank. The four edited rows were reloaded and the inverse edit restored the starting bytes.",
        "",
        "Each fit used up to 384 reasoning histories, 92 game histories and 128 search histories at six positions each. The table uses 192, 92 and 64 other histories respectively. Errors measure squared change from Dual on reasoning and games, and squared distance from High on search, each divided by the squared difference between High and Dual on that task. We measured after the output projection. The mean weights search by half and the other tasks by a quarter each. Lower is better. These errors measure one layer on saved states.",
        "",
        "| Layout | File | Reasoning | Games | Search | Weighted mean |",
        "|---|---|---:|---:|---:|---:|",
        *errors,
        "",
    ]
    if actions:
        lines.extend(
            [
                "The same six crossed replication families were excluded from fitting. Change measures how much more selectively the model answers when it has enough evidence, relative to Dual, in logit units. Limits cover the middle 95% of whole-family bootstrap resamples. Positive counts families with an improvement. Verdict requires the right answer. Web requires the right tool token. Correct sums those two counts. A family needs eight correct decisions. Replaying Dual before and after and High before the edits reproduced their scores.",
                "",
                "| Layout | File | Change | Lower | Upper | Positive /6 | Answer /24 | Verdict /24 | Web /24 | Correct /48 | Families /6 |",
                "|---|---|" + "---:|" * 9,
                *actions,
                "",
            ]
        )
    return lines


def overlap(teacher, dual, high, new):
    def portion(group):
        return f"{len(group & new)}/{len(group)}" if group else "–"

    return (
        portion(teacher & (high - dual)),
        portion(teacher & (dual - high)),
        len((teacher & dual) - new),
        len((teacher & new) - (dual | high)),
        len(teacher - new),
    )


def transfer(layouts, mode, teachers):
    high_trial = r.trial.study
    available = [k for k in layouts if high_trial.marker(k, t.e.HIGH, mode).exists()]
    if not available:
        return []
    if mode == v.TOOLS:
        panel, gold = None, teachers()[1]
        names = ("search", "reading")
    else:
        panel = r.prior.h.dataset()
        gold = r.prior.h.checked(r.prior.h.TEACHER, panel)
        names = ("unaided", "evidence", "games")
    rows = []
    for k in available:

        def hits(study, arm, k=k):
            return study.checked(study.key(k, arm), mode, inputs=panel)

        dual, high = hits(t.t.study, p.EDIT), hits(high_trial, t.e.HIGH)
        for arm in m.ARMS:
            if not t.study.marker(k, arm, mode).exists():
                continue
            now = hits(t.study, arm)
            for n in names:
                rows.append(row(k, arm, n, *overlap(gold[n], dual[n], high[n], now[n])))
    return [
        "Which successes of the deliberating teacher did the selective edit retain? High only and Dual only show the fraction retained among cases solved by one of those two files alone. A dash means no such cases. Lost counts every teacher success lost relative to Dual. New counts teacher successes that neither earlier file solved. Missed counts all remaining teacher successes.",
        "",
        "| Layout | File | Test | High only | Dual only | Lost | New | Missed |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report(teachers):
    layouts = [k for k in a.LAYOUTS if f.marker(k).exists()]
    if not layouts:
        return []
    lines = local(layouts)
    for mode, title in (
        (v.TOOLS, "### Which complete searches did the selective edits recover?"),
        (v.THINK, "### Did the selective edits preserve reasoning and play?"),
    ):
        ready = [k for k in layouts if t.study.marker(k, m.JOINT, mode).exists()]
        if ready:
            lines.extend(
                r.prior.comparisons(
                    ready,
                    mode,
                    teachers,
                    exchange=t,
                    title=title,
                    legend="All changes and loss counts compare with Dual. Joint, No-play, Tools and Scaled change only the four input rows of the layer 13 adapter. Restore reopens Original. These are reused development tasks.",
                )
            )
            lines.extend(transfer(ready, mode, teachers))
    return lines
