"""Recompute teacher overlap from independent replies and measured internal signals."""

import dense_three_mode_trial as trial
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit = trial.fit
fresh = trial.fresh
prev = fit.tx.previous
gap = fresh.repair.earlier
TITLE = "**Do the directions most sensitive to evidence preserve teacher decisions?**"
ANCHOR = "do-the-directions-most-sensitive-to-evidence-preserve-teacher-decisions"


def milestones():
    yield fit.READY
    for p in (trial.PANEL, trial.TOOLS):
        yield trial.marker(p, fit.RESET)


def calibration(doc):
    rows = []
    for a in fit.EDITS:
        norm, drift, rounding, right = doc["stats"][a]
        rows.append(
            row(
                a,
                *doc["cv"][a],
                right,
                f"{norm:.2f}",
                f"{drift:.5f}",
                f"{rounding:.5f}",
            )
        )
    return [
        "Only training data. Teacher share is the fraction of the squared block 65 contrast in each band. Ratio measures squared response to evidence relative to other variation and the ridge penalty. Rank uses only the student inputs and pairings.",
        "",
        *table(
            "Directions/Highest ratio/Lowest ratio/Teacher share",
            [
                row(
                    f"{i + 1}–{i + 12}",
                    f"{doc['energy'][i]:.4f}",
                    f"{doc['energy'][i + 11]:.4f}",
                    f"{100 * sum(doc['weights'][i : i + 12]):.2f}%",
                )
                for i in range(0, fit.N, 12)
            ],
            1,
        ),
        "Four training folds hold out two underlying problems per task. Sign measures agreement with the teacher’s evidence preference on 1,152 inputs. Order compares the two states after averaging the six readings of each. All requires twelve agreements per presentation. Both use 96 presentations. Stored measures agreement after refitting on all inputs. Norm measures the common row change. Drift is the largest absolute change on 1,128 protected training command inputs. Rounding measures relative row error.",
        "",
        *table("Edit/Sign/Order/All/Stored/Norm/Drift/Rounding", rows, 1),
    ]


def by_problem(scores, teacher):
    """Keep all instructions, names, presentations and answer codes together."""
    rows = []
    for before, after in (
        (fit.BASE, fit.FULL),
        (fit.RANDOM, fit.FIRST),
        (fit.NULL, fit.FIRST),
        (fit.FIRST, fit.FULL),
    ):
        for unit in ("both", "complete"):
            old = scores[before][unit] & teacher[unit]
            new = scores[after][unit] & teacher[unit]
            for family in fresh.panel.FAMILIES:
                delta = [0] * 8
                plus = minus = 0
                for item in old ^ new:
                    group = item if unit == "complete" else item[0]
                    _, _, kind, i = group.split("-")
                    if kind == family:
                        plus += int(item in new)
                        minus += int(item in old)
                        delta[int(i)] += 1 if item in new else -1
                rows.append(
                    row(
                        before,
                        after,
                        unit,
                        family,
                        plus,
                        minus,
                        sum(x > 0 for x in delta),
                        sum(x < 0 for x in delta),
                        delta.count(0),
                        *prev.clustered(delta),
                    )
                )
    return [
        "Paired changes on teacher successes. Gained and Lost count sets. Improved, Declined and Tied count the eight underlying problems within each task. Low and High are the middle 95% of net changes under resampling those eight problems together with all their variants. A tie can include no teacher successes.",
        "",
        *table(
            "From/To/Unit/Task/Gained/Lost/Improved/Declined/Tied/Net/Low/High", rows, 4
        ),
    ]


def task_results(qs, answers, signals):
    r = isolated(prev)
    r.fit = fit
    tag = r.TEACHER
    families = fresh.panel.FAMILIES
    score = lambda items: r.score.score(qs, items, families)[1]
    target = score(answers[tag])
    base = score(answers[fit.FULL])
    rows = []
    for arm, values in signals.items():
        symbols = gap.previous.gate.signs(qs, values)
        predicted = score(
            [
                [q.uid, t, 1, True, fresh.panel.t.DIRECT]
                for q, t in zip(qs, symbols, strict=True)
            ]
        )
        actual = score(answers[arm])
        for key, teacher in target.items():
            x, y, z = (h[key] & teacher for h in (predicted, actual, base))
            rows.append(
                row(
                    arm,
                    key,
                    len(teacher),
                    len(x),
                    len(y),
                    len(x - y),
                    len(y - x),
                    len(y - z),
                    len(z - y),
                )
            )
    lines = r.retention(qs, answers, True) + r.paired(qs, answers, True)
    return [
        "On teacher successes only, Signal decodes the sign of the measured comparison at block 13 and Reply scores independently completed answers. Dropped and Recovered compare these two stages. Gains and losses compare actual replies with the full ridge edit.",
        "",
        *table(
            "File/Unit/Teacher/Signal/Reply/Dropped/Recovered/Gain vs ridge/Loss vs ridge",
            rows,
            2,
        ),
        *by_problem({k: score(v) for k, v in answers.items()}, target),
        *[
            line.replace("New draw of eight", "Previously studied draw of eight")
            .replace("19-block parent Thought", "15-block baseline Late")
            .replace("Thought", "Late")
            for line in lines
        ],
    ]


def replies():
    p = trial.PANEL
    if not trial.marker(p, fit.RESET).is_file():
        return []
    z = trial.stage()
    z.checked(p, fit.RESET)
    if z.checked(p, fit.BASE)[:2] != fresh.stage().checked(fresh.PANEL, fit.BASE)[:2]:
        raise ValueError("Earlier Late results changed")
    qs = fresh.questions()
    answers = {
        prev.TEACHER: [
            [q.uid, t.strip() if done else "", n, done, fresh.panel.t.DIRECT]
            for q, (_, t, n, done) in zip(
                qs, fresh.reference().checked()["rows"], strict=True
            )
        ]
    }
    c = isolated(prev.cost)
    c.trial, c.gain = z, z.gain
    signals = {}
    runtime = []
    for a in fit.ORDER[:-1]:
        records, h, sec, rss = z.checked(p, a)
        signals[a] = h
        answers[a] = prev.direct.score.bridge.decode(qs, records)
        runtime.append(c.cost(p, a, sec, rss, len(qs)))
    return [
        "All files used the same 589.6 MB deployment size and 24-token allowance. Late reproduced its earlier 1,152 answers and comparison signals, including on restoration. This draw was previously examined, and the fitting problems were separate.",
        "",
        *task_results(qs, answers, signals),
        *c.cost_table(runtime),
    ]


def tools():
    if not trial.marker(trial.TOOLS, fit.RESET).exists():
        return []
    current = trial.evidence().stage(True)
    current.checked(fit.RESET)
    before = current.checked(fit.BASE)
    earlier = fresh.repair.evidence().stage(True).checked(fit.BASE)
    if before[:2] != earlier[:2] or before[4] != earlier[4]:
        raise ValueError("Late tool control changed")
    teacher = trial.prior.control.logic.native.study.previous.route.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    rows = []
    for a in fit.ORDER[:-1]:
        hits = current.checked(a)[0]
        for kind in ("search", "reading"):
            rows.append(
                prev.cost.relative(a, kind, hits[kind], before[0][kind], teacher[kind])
            )
    return [
        "Autonomous search and matched reading. Restoring Late reproduced all 240 sessions. Count gains and losses among teacher successes.",
        "",
        *table("File/Task/Teacher/Kept/Missed/Gained/Lost", rows, 2),
    ]


def report():
    if not fit.READY.exists():
        return []
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *calibration(fit.checked()),
        *replies(),
        *tools(),
    ]
