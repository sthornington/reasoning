"""Fixed-budget readout recovery, paired against the original compact network."""

import dense_three_drift_transfer_report as transfer
import dense_three_refold_report as previous
import dense_three_route_fit_report as route
import dense_three_translate_tools as tools
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Can the compact model learn to activate its own command head?**"
trial, fit = tools.trial, tools.fit


def milestones():
    yield fit.READY
    yield trial.marker(fit.RESET)
    yield tools.stage().marker(fit.RESET)
    yield trial.marker(fit.RESET, trial.TRANSFER)
    yield transfer.teacher().marker(transfer.score.s.TEST)


def replies():
    if not trial.marker(fit.RESET).exists():
        return []
    r = isolated(previous)
    r.trial, r.f = trial, fit
    lines = r.performance()
    if not lines or not lines[0].startswith("Restoring the compact file"):
        raise ValueError("Unexpected deployment report")
    lines[0] = (
        "Reinstalling the original head reproduced all 1,344 compact replies. Joint is the 1.82B reference. Throughout is the 1.54B control. Opening and Action count correct first tokens. Short and History count complete answers on 384 and 960 prompts. Stopped counts terminations across both panels."
    )
    qs = trial.t.b.confirm.questions()
    baseline = None
    changes = []
    for arm in fit.ORDER[:-1]:
        short = trial.checked(arm)[0][-384:]
        _, _, hits = previous.br.score(qs, previous.br.decode(qs, short), None)
        if baseline is None:
            baseline = hits
            prior = short
        values = [
            v
            for key in previous.br.scoring.UNITS[:3]
            for v in (len(hits[key] - baseline[key]), len(baseline[key] - hits[key]))
        ]
        changes.append(
            row(arm, sum(x != y for x, y in zip(short, prior, strict=True)), *values)
        )
    return [
        *lines,
        "Changes on all short prompts relative to Throughout. Changed counts different token sequences or decoded replies. Gains and losses include all correct outcomes regardless of teacher success.",
        "",
        *table(
            "File/Changed/Gained answers/Lost answers/Gained reversals/Lost reversals/Gained sets/Lost sets",
            changes,
            1,
        ),
    ]


def sessions():
    s = tools.stage()
    if not s.marker(fit.RESET).is_file():
        return []
    s.checked(fit.RESET)
    goal = route.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    rows = []
    for arm in tools.ORDER[:-1]:
        hits, _, _, sec, _ = s.checked(arm)
        shared = [hits[k] & goal[k] for k in ("search", "reading")]
        if arm == fit.BASE:
            base = shared
        values = [
            v
            for a, b in zip(shared, base, strict=True)
            for v in (len(a), len(a - b), len(b - a))
        ]
        rows.append(row(arm, *values, f"{sec:.2f}"))
    return [
        "Independent sessions with up to three turns on the same evidence snapshot. Search and Reading count retained teacher successes out of 188 and 48 respectively. Restoring Throughout reproduced every session.",
        "",
        *table("File/Search/Gained/Lost/Reading/Gained/Lost/Seconds", rows, 1),
    ]


def sealed():
    panel = trial.TRANSFER
    if not trial.marker(fit.RESET, panel).exists():
        return []
    trial.checked(fit.RESET, panel=panel)
    z = transfer.score
    qs = z.d.stage().questions()
    results = {
        arm: z.bridge.decode(qs, trial.checked(arm, panel=panel)[0])
        for arm in trial.COMPARE[:-1]
    }
    teacher = transfer.teacher()
    if teacher.marker(z.s.TEST).is_file():
        results["120B"] = teacher.checked(z.s.TEST)["rows"]
    rows = []
    hits = {}
    for arm, answers in results.items():
        raw, h = z.bridge.scoring.score(qs, answers, z.d.FAMILIES)
        hits[arm] = h["both"]
        rows.append(row(arm, raw[1], raw[2], raw[3], *z.counts(h["both"])[:4]))
    lines = [
        "Reinstalling Throughout reproduced all 1,152 transfer replies. There are 32 problems, three views and three answer conventions. The last four columns count complete four-answer sets, up to 96 per view. All requires success across all views. Students have 24 tokens and the teacher has 768.",
        "",
        *table("File/Valid/Correct/Reversals/Familiar/Words/Structure/All", rows, 1),
    ]
    if "120B" in hits:
        overlap = [
            row(arm, *transfer.paired(hits[arm], hits[fit.BASE], hits["120B"]))
            for arm in trial.COMPARE[:-1]
        ]
        lines.extend(
            [
                "Retention among teacher successes. Missed, Gained and Lost refer to the intersection across all views. Changes compare with Throughout.",
                "",
                *table(
                    "File/Familiar/Words/Structure/All/Missed/Gained/Lost", overlap, 1
                ),
            ]
        )
    return lines


def report():
    if not fit.READY.exists():
        return []
    doc = fit.checked()
    rows = [
        row(arm, *(f"{v:.5f}" for v in doc["rmse"][arm]))
        for arm in (fit.BASE, fit.BOTH, fit.WRONG)
    ]
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-compact-model-learn-to-activate-its-own-command-head). The fit uses the 1.82B student's scores on 5,208 development prefixes. Matched replaces 25 existing rows, detector only the last row and coordinates the other 24. Shifted uses the wrong pairing within groups. Each head has the same byte count.",
        "",
        '<a id="can-the-compact-model-learn-to-activate-its-own-command-head"></a>',
        "",
        "Training errors only. Root mean squared differences from the larger student's scores on unrelated reasoning and stopping positions and two groups of argument examples. Action covers the first 24 outputs and Gate the detector.",
        "",
        *table(
            "File/Unrelated action/Gate/Group 1 action/Gate/Group 2 action/Gate",
            rows,
            1,
        ),
        *replies(),
        *sessions(),
        *sealed(),
    ]
