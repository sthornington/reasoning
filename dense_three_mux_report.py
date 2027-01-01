"""Aggregate selection contrasts, autonomous replies and prior capability checks."""

import dense_three_mux_trial as study
import dense_three_threshold_report as reference
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Can the four channels select between two record values?**"
ANCHOR = "can-the-four-channels-select-between-two-record-values"
fit = study.fit
engine = study.stage()


def milestones():
    yield fit.READY
    for panel in study.PANELS:
        yield engine.marker(panel, fit.RESET)


def training(doc):
    who, code, difference, direct = doc["probe"]
    scores = []
    errors = []
    for arm in fit.EDITS:
        n, m = doc["cv"][arm]
        scores.append(row(arm, n, m, n - m))
        errors.append(row(arm, *(f"{v:.6f}" for v in doc["stats"][arm])))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#"
        + ANCHOR
        + "). Calibration uses comparisons of parcel weights from eight separate scenarios. In each fold two scenarios were held out. These are predictions from measured activations. The deployment tests below require independent generation.",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"Linear probes recovered the requested position on {who} of 1,152 prompts and the combined rule and answer code on {code}. On 192 disagreements at the central cutoff, the direction of the difference between the two internal record values was recovered on {difference} prompts and the sign of the requested value on {direct}. The training targets come from the student’s own activation on matching amounts. The calibration groups and instructions tell us which record to use.",
        "",
        "Agreement with the internal training target. Disagree covers the 192 prompts where changing the requested name should change the answer. Remaining covers the other 960 prompts. Direct fits one requested value, Pool averages the two values, Route learns each separately, and Swap interchanges the two. Wide and Other multiply the difference in Route and Swap by four.",
        "",
        *table("File/Overall/Disagree/Remaining", scores, 1),
        f"Each stored file has the same four gates. Gate and Up give the largest relative rounding errors of the changes written to each type of row. The update was projected away from {doc['rank']} training command directions. RMS and Max measure residual changes on those inputs after reloading the file.",
        "",
        *table("File/Gate/Up/Gate RMS/Gate max/Up RMS/Up max", errors, 1),
    ]


def prior_tasks(z):
    panel = study.FRESH
    if not engine.marker(panel, fit.RESET).exists():
        return []
    engine.checked(panel, fit.RESET)
    fresh = study.donor.fresh
    qs = fresh.questions()
    bridge = z.offset.p.direct.score.bridge
    teacher = fresh.reference().checked()["rows"]
    reference_rows = [
        [q.uid, text.strip() if done else "", n, done, engine.logic.panel.t.DIRECT]
        for q, (_, text, n, done) in zip(qs, teacher, strict=True)
    ]
    target = bridge.scoring.score(qs, reference_rows, engine.logic.panel.FAMILIES)[1]
    hits = {}
    counts, costs = [], []
    for arm in fit.ORDER[:-1]:
        replies, _, sec, rss = engine.checked(panel, arm)
        costs.append(z.cost(panel, arm, sec, rss, len(qs)))
        hits[arm] = bridge.scoring.score(
            qs, bridge.decode(qs, replies), engine.logic.panel.FAMILIES
        )[1]
        for key in ("answer", "reversal", "both"):
            counts.append(
                z.relative(arm, key, hits[arm][key], hits[fit.BASE][key], target[key])
            )
        for family in engine.logic.panel.FAMILIES:
            scope = {u for u in target["both"] if u[0].split("-")[2] == family}
            counts.append(
                z.relative(
                    arm, family, hits[arm]["both"], hits[fit.BASE]["both"], scope
                )
            )
    return [
        "Previous 1,152 independent questions. Within the 120B teacher’s successes, compare each file to Matched. Both and each family require all four replies. Matched reproduced the previous replies and signals and was restored.",
        "",
        *table("File/Check/Teacher/Kept/Missed/Gained/Lost", counts, 2),
        *z.cost_table(costs),
    ]


def report():
    if not fit.READY.exists():
        return []
    z = isolated(reference)
    z.trial, z.gain = engine, engine.gain
    numerical = z.cross()
    if numerical:
        numerical[0] = numerical[0].replace(
            "New numerical controls.", "Previously studied numerical controls."
        )
        numerical = [
            line.replace(" Changing the readout left upstream signals unchanged.", "")
            for line in numerical
        ]
    return [*training(fit.checked()), *numerical, *prior_tasks(z), *z.tools()]
