"""Interpret transfer only through independent responses and teacher overlap."""

import dense_three_preference_report as previous
import dense_three_selection_trial as trial
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit = trial.fit
TITLE = "**Can the teacher transfer the effect of choosing between records?**"
ANCHOR = "can-the-teacher-transfer-the-effect-of-choosing-between-records"


def milestones():
    yield fit.READY
    for p in trial.PANELS:
        yield trial.marker(p, fit.RESET)
    yield trial.fresh.DEST


def comparisons():
    if not trial.marker(trial.NEW, fit.RESET).is_file():
        return []
    s = trial.stage(trial.NEW)
    s.checked(trial.NEW, fit.RESET)
    r = previous.earlier
    qs = s.cases.questions()
    all_correct = r.score.comparisons(qs, [q.answer for q in qs])
    scopes = {"all": all_correct}
    if trial.fresh.DEST.is_file():
        scopes["teacher"] = r.score.comparisons(
            qs,
            [
                text if done else ""
                for _, text, _, done in trial.fresh.reference().checked()["rows"]
            ],
        )
    scores = {
        a: r.counts(qs, s.checked(trial.NEW, a)[0])
        for a in (fit.prev.REMOVE, *fit.EDITS)
    }
    rows = []
    for label, scope in scopes.items():
        for arm in (fit.prev.REMOVE, fit.OUTPUT, fit.SHAM):
            for k in r.score.cases.FAMILIES:
                old, new = scores[arm][k], scores[fit.CAUSE][k]
                hits = r.hits(scope[k], r.score.EIGHT)
                a, b = (r.hits(v, r.score.EIGHT) & hits for v in (old, new))
                m = r.query_totals(old, new, scope[k])
                rows.append(row(label, arm, k, *m[5:], len(b - a), len(a - b)))
    return [
        "Causal versus each reference. Pair changes cover switches and stable cases together. Low and High resample eight whole scenarios. Last two columns count complete sets of eight.",
        "",
        *table(
            "Scope/Reference/Task/Gained/Lost/Net/Low/High/Set gain/Set loss", rows, 3
        ),
    ]


def report():
    if not fit.READY.exists():
        return []
    z = isolated(previous)
    z.trial, z.fit = trial, fit
    rows = []
    for arm, values in fit.checked()["stats"].items():
        rows.append(row(arm, *(f"{v:.5f}" for v in values[:-1]), values[-1]))
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Training on 2,304 student states with 768 teacher prompts. Guard measures maximum command drift, After measures continuation drift. Desired gives the size of the teacher selection component. Initial and Error compare the full signal to the intended correction before and after fitting. Name measures the residual preference. Residual compares the fitted interaction alone to its teacher target. Values use root mean squares except Guard and Agree. Agree counts signs matching the intended signal.",
        "",
        *table("File/Guard/After/Desired/Initial/Error/Name/Residual/Agree", rows, 1),
        *z.panel_report(trial.NEW),
        *comparisons(),
        *z.panel_report(trial.TOOLS),
    ]
