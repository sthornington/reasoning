"""Counterfactual supervision against problem-level decisions and transfer."""

import dense_three_balance_trial as trial
import dense_three_bridge_report as br
import dense_three_inventory_report as inv
import dense_three_transfer_report as transfer
from dense_channel_report import table
from followups import row

f, x, b = trial.model, trial.model.x, trial.b
TITLE = "**Can a teacher show the smaller model which quantity matters?**"


def milestones():
    yield f.READY
    for panel in (trial.SHORT, trial.LONG):
        yield trial.marker(panel, f.RESET)


def replication():
    if not trial.marker(trial.SHORT, f.RESET).is_file():
        return []
    trial.checked(trial.SHORT, f.RESET)
    z = trial.repeat.stage()
    qs = z.questions()
    earlier = b.confirm.questions()
    teacher = z.study().teacher()
    key = None
    if teacher.marker(x.s.TEST).is_file():
        key = br.scoring.score(qs, teacher.checked(x.s.TEST)["rows"], x.KINDS)[1]
    goal = br.scoring.score(
        earlier, b.confirm.study().teacher().checked(x.s.TEST)["rows"], b.t.KINDS
    )[1]
    answers, protected, overlap = [], [], []
    for arm in f.ORDER[:-1]:
        items, sec, rss = trial.checked(trial.SHORT, arm)
        responses = br.decode(qs, items[: x.N])
        raw, hit = br.scoring.score(qs, responses, x.KINDS)
        sets = inv.joint(hit["both"])
        down, up, _, bad = map(
            sum, zip(*inv.irrelevant(qs, responses).values(), strict=True)
        )
        n = len(items) + len(b.d.source.repeats(len(items)))
        answers.append(
            row(
                arm,
                *raw[1:5],
                down + up,
                bad,
                *(len(sets[k]) for k in ("start", "remove", "all")),
                f"{1000 * sec / n:.2f}",
                f"{rss:.1f}",
            )
        )
        valid, _, hits = br.score(earlier, br.decode(earlier, items[x.N :]), goal)
        if arm == f.BASE:
            before = hits
        protected.append(
            row(
                arm,
                valid,
                *(
                    v
                    for u in br.scoring.UNITS[:3]
                    for v in (
                        len(hits[u]),
                        len(hits[u] - before[u]),
                        len(before[u] - hits[u]),
                    )
                ),
            )
        )
        if key is not None:
            shared = inv.joint(hit["both"] & key["both"])
            overlap.append(
                row(
                    arm,
                    *(len(hit[u] & key[u]) for u in br.scoring.UNITS),
                    len(shared["remove"]),
                    len(shared["all"]),
                )
            )
    if key is not None:
        target = inv.joint(key["both"])
        overlap.insert(
            0,
            row(
                "120B",
                *(len(key[u]) for u in br.scoring.UNITS),
                len(target["remove"]),
                len(target["all"]),
            ),
        )
    return [
        "Second inventory draw with eight separate problems. Valid and Correct cover 480 replies, Right and Wrong require opposite answers, Flips and Invalid count the 192 irrelevant changes. Start and Remove require successful decisions under both distractor levels. All requires every variation. Each of these three tests has 24 sets. Timing covers all 864 requests plus repeats. Peak resident memory is in MiB. Rollback reproduced all tokens.",
        "",
        *table(
            "Edit/Valid/Correct/Right/Wrong/Flips/Invalid/Start/Remove/All/ms per request/RSS",
            answers,
            1,
        ),
        *(
            []
            if key is None
            else [
                "Scores also achieved by the teacher on the second inventory draw.",
                "",
                *table("File/Answers/Reversals/Four/Twelve/Remove/All", overlap, 1),
            ]
        ),
        "Original short-answer comparison. Changes relative to Base count gains and losses on the same teacher successes.",
        "",
        *table(
            "Edit/Valid/Answers/Gained/Lost/Reversals/Gained/Lost/Four/Gained/Lost",
            protected,
            1,
        ),
    ]


def generalization():
    if not trial.marker(trial.LONG, f.RESET).is_file():
        return []
    trial.checked(trial.LONG, f.RESET)
    z = transfer.d.stage()
    qs = z.questions()
    teacher = z.study().teacher()
    rows, others, retained = [], [], []
    key = None
    if teacher.marker(x.s.TEST).is_file():
        key = br.scoring.score(qs, teacher.checked(x.s.TEST)["rows"], b.t.KINDS)[1][
            "both"
        ]
    for arm in f.ORDER[:-1]:
        items, sec, _ = trial.checked(trial.LONG, arm)
        valid, _, hit = br.score(qs, br.decode(qs, items), None)
        groups = hit["both"]
        if arm == f.BASE:
            original = groups
        rows.append(
            row(
                arm,
                valid,
                len(hit["answer"]),
                len(hit["reversal"]),
                *transfer.counts(groups)[:4],
                len(hit["complete"]),
                f"{sec:.2f}",
            )
        )
        for name in b.t.KINDS:
            others.append(row(arm, name, *transfer.counts(groups, name)[:4]))
        if key is not None:
            common = groups & key
            retained.append(
                row(
                    arm,
                    *transfer.counts(common)[:4],
                    len(common - original),
                    len((original & key) - common),
                )
            )
    if key is not None:
        retained.insert(0, row("120B", *transfer.counts(key)[:4], 0, 0))
    return [
        "Transfer on 1,152 prompts. Each view has 96 sets and each family has 24 per view. All requires matching all three views of the same problem and answer code. Twelve requires success with every code in a single view. Rollback reproduced all tokens.",
        "",
        *table(
            "Edit/Valid/Answers/Reversals/Familiar/Words/Structure/All/Twelve/Seconds",
            rows,
            1,
        ),
        *table("Edit/Family/Familiar/Words/Structure/All", others, 2),
        *(
            []
            if not retained
            else [
                "Complete sets also solved by the teacher. Gains and losses relative to Base count each view separately.",
                "",
                *table("Edit/Familiar/Words/Structure/All/Gained/Lost", retained, 1),
            ]
        ),
    ]


def report():
    if not f.READY.is_file():
        return []
    doc = f.checked(verify=True)
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-a-teacher-show-the-smaller-model-which-quantity-matters). "
        "Leave one of eight shelf problems out at a time. Signs use all 480 prompts. Flips count 192 comparisons changing only the other shelf. Start and Remove count correct decisions on both sides of 96 real changes each. Ranked measures the correct direction even when both scores have the same sign. These predictions use saved activations before weight export.",
        "",
        *table(
            "Fit/Signs/Flips/Start/Ranked/Remove/Ranked",
            [row(k, *doc["cv"][k]) for k in f.ORDER[:-1]],
            1,
        ),
        "Direct uses teacher signs. Paired emphasizes changes in those signs. Distance uses the training problem's numerical gap and Combined also emphasizes paired changes. Reverse subtracts the paired correction. Relative size compares correction norm to the original premise readout. Error measures rounding and Drift covers 1,440 protected positions.",
        "",
        *table(
            "Fit/Relative size/Error/Drift",
            [row(k, *(f"{v:.6f}" for v in doc["errors"][k])) for k in f.EDITS],
            1,
        ),
        *replication(),
        *generalization(),
    ]
