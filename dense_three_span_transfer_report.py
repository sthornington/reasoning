"""Score changes to reasoning from the tool detector on new problems."""

import dense_three_span_transfer as trial
import dense_three_transfer_report as transfer
from dense_channel_report import table
from followups import row

br, d = transfer.bridge, trial.panel


def shifts(current, baseline, goal):
    conv = transfer.by_view
    all_views = [set.intersection(*conv(x)) for x in (current, baseline, goal)]
    rows = []
    for label, now, prev, target in zip(
        (*d.VIEWS, "all"),
        (*conv(current), all_views[0]),
        (*conv(baseline), all_views[1]),
        (*conv(goal), all_views[2]),
        strict=True,
    ):
        saved, old = now & target, prev & target
        rows.append(
            [
                label,
                len(target),
                len(saved),
                len(target - saved),
                len(saved - old),
                len(old - saved),
            ]
        )
    return rows


def report():
    stage = trial.stage()
    if not stage.marker(trial.RESET).exists():
        return []
    trial.checked(trial.RESET)
    panel = d.stage()
    qs = panel.questions()
    teacher = panel.study().teacher()
    goal = None
    if teacher.marker(d.s.TEST).exists():
        goal = br.scoring.score(qs, teacher.checked(d.s.TEST)["rows"], d.FAMILIES)[1][
            "both"
        ]
    results, gaps = [], []
    for arm in trial.ORDER[:-1]:
        items, sec, rss = trial.checked(arm)
        totals, hits = br.scoring.score(qs, br.decode(qs, items), d.FAMILIES)
        if arm == trial.ZERO:
            first, reference = items, hits["both"]
        changed = sum(a != b for a, b in zip(first, items, strict=True))
        n = d.N + len(trial.t.b.d.source.repeats(d.N))
        results.append(
            row(
                arm,
                changed,
                totals[1],
                totals[2],
                totals[3],
                *transfer.counts(hits["both"])[:4],
                f"{1000 * sec / n:.2f}",
                f"{rss:.1f}",
            )
        )
        if goal is not None:
            gaps.extend(row(arm, *v) for v in shifts(hits["both"], reference, goal))
    return [
        "Independent reasoning check after the tool edits. These 1,152 prompts come from 32 new problems with three answer codes, four premise and instruction combinations and three versions. Zero replays the plain student. Mix enables the source refit without the detector. Prior adds the detector. Joint includes the longer argument repair. Restoration reproduced every Zero reply. Changed counts replies differing from Zero. Each view has 96 complete sets. All requires a complete set in all three views. Timing includes repeat requests and RSS is in MiB.",
        "",
        *table(
            "Head/Changed/Valid/Correct/Reversals/Familiar/Words/Structure/All/ms per request/RSS",
            results,
            1,
        ),
        *(
            [
                "Sets solved by the 120B reference with 768 tokens. Students used 24. Gains and losses compare the teacher successes retained by each version with those retained by Zero.",
                "",
                *table("Head/View/Teacher/Kept/Missed/Gained/Lost", gaps, 2),
            ]
            if gaps
            else []
        ),
    ]
