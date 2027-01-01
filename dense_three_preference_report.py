"""Compare the stand-alone stored correction to the original, parent and controls."""

import dense_three_preference_trial as trial
import dense_three_tail_report as earlier
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit = trial.fit
TITLE = "**Can four saved rows remove the preference for one name?**"
ANCHOR = "can-four-saved-rows-remove-the-preference-for-one-name"


def milestones():
    yield fit.READY
    for panel in trial.PANELS:
        yield trial.marker(panel, fit.RESET)
    yield trial.fresh.DEST


def training():
    stats = fit.checked()["stats"]
    rows = []
    for arm in fit.EDITS:
        values = stats[arm]
        rows.append(row(arm, *(f"{v:.5f}" for v in values[:-1]), values[-1]))
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Calibration only, 2,304 prompts. All four edits start from Boost. Remove targets the name preference, Emphasis gives extra weight to the middle comparisons with different levels, Selection targets the useful interaction instead and Rotated uses the preference from another scenario.",
        "",
        "Norm measures the stored change. Guard gives maximum drift on command inputs. After measures change in value inputs following a reply. Error and Initial give signal error against each intended intervention after and before fitting. Rounding is relative weight error. Before and Remaining give the name effect. Interaction gives the change in the selection effect. These signal and continuation measurements use root mean squares. Agree counts matching signs with each intended signal.",
        "",
        *table(
            "Edit/Norm/Guard/After/Error/Initial/Rounding/Before/Remaining/Interaction/Agree",
            rows,
            1,
        ),
    ]


def panel_report(panel):
    if not trial.marker(panel, fit.RESET).is_file():
        return []
    r = isolated(earlier.reference)
    r.trial = trial.stage(panel)
    r.gain = r.trial.gain
    if panel == trial.TOOLS:
        return r.tools()
    r.teacher = trial.fresh if panel == trial.NEW else trial.prior.fresh
    r.trial.checked(panel, fit.RESET)
    qs = r.trial.cases.questions()
    scores = {
        arm: earlier.counts(qs, r.trial.checked(panel, arm)[0])
        for arm in fit.ORDER[:-1]
    }
    teacher = None
    if r.teacher.DEST.is_file():
        teacher = r.score.comparisons(
            qs,
            [
                text if done else ""
                for _, text, _, done in r.teacher.reference().checked()["rows"]
            ],
        )
    caption = (
        "Fresh scenarios and identifiers, sealed after fitting."
        if panel == trial.NEW
        else "Earlier scenarios used to diagnose name preference."
    )
    lines = [
        s.replace("New numerical controls.", caption).replace(
            " Changing the readout left upstream signals unchanged.", ""
        )
        for s in r.cross()
    ]
    rows = []
    for kind in r.score.cases.FAMILIES:
        for arm in fit.EDITS:
            parent = scores[fit.BOOST][kind]
            current = scores[arm][kind]
            for subset, scope in [
                ("all", r.score.comparisons(qs, [q.answer for q in qs])[kind]),
                *([("teacher", teacher[kind])] if teacher else []),
            ]:
                before = earlier.hits(parent, "answer") & earlier.hits(scope, "answer")
                after = earlier.hits(current, "answer") & earlier.hits(scope, "answer")
                m = earlier.query_totals(parent, current, scope)
                rows.append(
                    row(
                        subset,
                        arm,
                        kind,
                        len(after - before),
                        len(before - after),
                        m[1],
                        m[3],
                        *m[4:],
                    )
                )
    return [
        *lines,
        "Compare the four-row change directly to Boost. Gain and Loss count individual answers. Switch and Stable require both replies. Plus and Minus count paired gains and losses. Low and High resample eight scenarios within each family. The teacher rows include only teacher successes.",
        "",
        *table(
            "Scope/File/Task/Gain/Loss/Switch/Stable/Total/Plus/Minus/Net/Low/High",
            rows,
            3,
        ),
    ]


def report():
    if not fit.READY.is_file():
        return []
    return [
        *training(),
        *(line for panel in trial.PANELS for line in panel_report(panel)),
    ]
