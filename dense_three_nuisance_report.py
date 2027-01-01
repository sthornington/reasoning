"""Score irrelevant changes alongside meaningful changes and protected decisions."""

import dense_three_bridge_report as br
import dense_three_inventory_report as inv
import dense_three_nuisance_trial as trial
from dense_channel_report import table
from followups import row

f, b, c, x = trial.f, trial.b, trial.c, trial.x
TITLE = "**Can we remove a distracting comparison from the premise signal?**"


def milestones():
    yield f.READY
    yield trial.stage().marker(f.RESET)
    yield trial.stage().study().teacher().marker(x.s.TEST)


def generated():
    z = trial.stage()
    if not z.marker(f.RESET).exists():
        return []
    trial.checked(f.RESET)
    qs = z.questions()
    guard = b.confirm.questions()
    goal = br.scoring.score(
        guard, b.confirm.study().teacher().checked(x.s.TEST)["rows"], b.t.KINDS
    )[1]
    teacher = z.study().teacher()
    held = None
    if teacher.marker(x.s.TEST).exists():
        held = br.scoring.score(qs, teacher.checked(x.s.TEST)["rows"], x.KINDS)[1]
    rows, protected, overlap = [], [], []
    base = {}
    for key in f.ORDER[:-1]:
        items, sec, rss = trial.checked(key)
        answers = br.decode(qs, items[: x.N])
        scores, hit = br.scoring.score(qs, answers, x.KINDS)
        down, up, _, bad = (
            sum(v) for v in zip(*inv.irrelevant(qs, answers).values(), strict=True)
        )
        sets = inv.joint(hit["both"])
        n = len(items) + len(b.d.source.repeats(len(items)))
        rows.append(
            row(
                key,
                scores[1],
                scores[2],
                scores[3],
                scores[4],
                down + up,
                bad,
                len(sets["start"]),
                len(sets["remove"]),
                len(sets["all"]),
                f"{sec * 1000 / n:.2f}",
                f"{rss:.1f}",
            )
        )
        if held is not None:
            data = inv.joint(held["both"] & hit["both"])
            overlap.append(
                row(
                    key,
                    *(len(hit[u] & held[u]) for u in br.scoring.UNITS),
                    len(data["remove"]),
                    len(data["all"]),
                )
            )
        valid, _, kept = br.score(guard, br.decode(guard, items[x.N :]), goal)
        if key == f.PRIOR:
            base = kept
        protected.append(
            row(
                key,
                valid,
                *(
                    v
                    for u in br.scoring.UNITS[:3]
                    for v in (
                        len(kept[u]),
                        len(kept[u] - base[u]),
                        len(base[u] - kept[u]),
                    )
                ),
            )
        )
    if held is not None:
        sets = inv.joint(held["both"])
        overlap.insert(
            0,
            row(
                "120B",
                *(len(held[u]) for u in br.scoring.UNITS),
                len(sets["remove"]),
                len(sets["all"]),
            ),
        )
    return [
        "New shelves, eight independent problems, 480 prompts. Right and wrong changes require two opposite decisions. Flips count valid responses changed by the irrelevant shelf alone. Bad counts incomplete distractor pairs. Start, Remove and All require complete sets under both distractor levels or all five views, out of 24. Timing over all 864 requests includes repeats. Peak resident memory is in MiB.",
        "",
        *table(
            "File/Valid/Correct/Right changes/Wrong changes/Flips/Bad/Start/Remove/All/ms per request/RSS",
            rows,
            1,
        ),
        *(
            [
                "Successes shared with the new 120B reference.",
                "",
                *table("File/Answers/Reversals/Four/Twelve/Remove/All", overlap, 1),
            ]
            if overlap
            else []
        ),
        "Earlier 384 prompts. Each measure counts teacher successes retained, then gained and lost compared with the expanded fit before projection.",
        "",
        *table(
            "File/Valid/Answer/Gain/Loss/Reversal/Gain/Loss/Four/Gain/Loss",
            protected,
            1,
        ),
    ]


def report():
    if not f.READY.exists():
        return []
    doc = f.checked(verify=True)
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-we-remove-a-distracting-comparison-from-the-premise-signal). "
        "The first table holds out each inventory problem in turn. Forced decisions use saved inputs. Flips are changes under an irrelevant intervention. Correct and Wrong require opposite answers under a real change. Ranked counts a positive movement even if both scores stay on the same side of zero. Each count has 192 pairs.",
        "",
        *table(
            "Fit/Flips/Correct/Ranked/Wrong",
            [row(k, *doc["cv"][k]) for k in f.ORDER[:-1]],
            1,
        ),
        "Full fits before new data. Size is correction norm relative to the original premise vector. Error is the largest relative rounding error. Drift is the largest change of any of four scores on the 1,440 training and guard positions. Remaining is the distractor contrast norm ratio on the fitting problems using the average change across the four stored rows.",
        "",
        *table(
            "Fit/Size/Error/Drift/Remaining",
            [row(k, *(f"{v:.6f}" for v in doc["metrics"][k])) for k in f.EDITS],
            1,
        ),
        *generated(),
    ]
