"""Locate lost decisions and report out-of-scenario training checks for nonlinear edits."""

from dense_three_group_screen import GROUP  # isort: skip

import dense_three_margin_fit as fit
import dense_three_margin_trial as test
import dense_three_mix_report as fresh_report
import dense_three_plane_report as delivery
import dense_three_rephrase_report as paired
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Can training on the weakest comparison protect earlier successes?**"
ANCHOR = "can-training-on-the-weakest-comparison-protect-earlier-successes"


def milestones():
    for cut in fit.CUTS:
        yield fit.marker(cut)
        yield test.fit.marker(cut)
        yield paired.trial.marker(paired.test.words[1], cut, fit.RESET)
        for p in test.exam.PANELS:
            yield test.fresh.marker(p, cut, fit.RESET)
        for p in (test.trial.REPLAY, test.trial.TOOLS):
            yield test.trial.marker(p, cut, fit.RESET)


def partition(reference, first, second):
    """Classify a loss by the signs on failed wordings only."""
    lost = reference - (first[0] & second[0])
    early = set()
    for answers, signs in (first, second):
        early.update(lost - answers - signs)
    return lost, early, lost - early


def trace(cut, reference):
    intact = paired.trial.BASE
    edits = (
        fit.BASE,
        paired.fit.ORIGINAL,
        paired.test.JOINT,
        paired.fit.factors.HYBRID,
    )
    panels = []
    for p in paired.test.words:
        paired.test.verify(p, cut)
        wider = paired.words.trial.stage(p)
        z = paired.trial.stage(p, cut)
        qs = paired.words.data.questions()[paired.words.data.section(p)]
        original = wider.checked(p, paired.words.trial.BASE)
        if original[:2] != wider.checked(p, paired.words.trial.RESET)[:2]:
            raise ValueError("Intact rollback changed")
        scores = {}
        for a, (raw, signals, *_) in [
            (intact, original),
            *((a, z.checked(p, a)) for a in edits),
        ]:
            answers = paired.words.measure(qs, paired.bridge.decode(qs, raw))[0][
                "answer"
            ]
            signs = delivery.gate.signs(qs, signals)
            sign_hits = paired.words.measure(
                qs, [[q.uid, s, 1, True, None] for q, s in zip(qs, signs, strict=True)]
            )[0]["answer"]
            scores[a] = (answers, sign_hits)
        panels.append(scores)
    first, second = panels
    ref = reference & first[intact][0] & second[intact][0]
    start = first[fit.BASE][0] & second[fit.BASE][0]
    rows = []
    for k in fit.TASKS:
        base = {x for x in ref if k == "total" or x[0] == k}
        for a in edits:
            lost, early, late = partition(base, first[a], second[a])
            if early & late or early | late != lost:
                raise ValueError("Invalid failure partition")
            rows.append(
                row(
                    k,
                    a,
                    len(base),
                    len(base - lost),
                    len(lost),
                    len(early),
                    len(late),
                    len(start & lost),
                )
            )
    return [
        "**Earlier generated answers.** Wider counts the decisions solved under both previous descriptions by the 589.68 MB student and the direct 120B teacher. Sign means at least one failed wording also had a wrong comparison sign. Remaining means the sign was right on every failed wording. Previously solved counts losses the starting repair still answered correctly under both descriptions. This is an overlapping subset of Lost. Both rollbacks reproduced.",
        "",
        *table("Task/Edit/Wider/Kept/Lost/Sign/Remaining/Previously solved", rows, 2),
    ]


def calibration(cut, fit=fit):
    doc = fit.checked(cut)
    ref = paired.trial.prior.source.fit.checked()["files"][cut]
    n = ref["bytes"] + fit.head(cut, fit.FULL).stat().st_size
    stats = [
        row(a, steps, f"{start:.2f}", f"{end:.2f}", f"{change:.3f}", f"{drift:.2e}")
        for a, (_, start, end, steps, drift, change) in doc["files"].items()
    ]
    scores = [row(k, a, *doc["scores"][a][k]) for k in fit.TASKS for a in fit.METHODS]
    return [
        f"**{cut}** has {ref['parameters']:,} model and adapter parameters and occupies {n:,} bytes including the comparison. The four-description baseline reproduced exactly. Each new file changes only the final eight rows. Compare the optimization objective before and after within each row. Change measures the Euclidean norm of the change in the eight rows. Drift is the largest absolute change on protected command projections.",
        "",
        *table("Edit/Steps/Before/After/Change/Drift", stats, 1),
        *table(
            "Task/Edit/Training/First/Second/Paired/All four/Flip/Stable/Sets/Codes/Intact/Kept/Gained/Lost/Missed",
            scores,
            2,
        ),
    ]


def independent(cut, test=test, note="These edits all use the strong penalty."):
    trial = test.trial
    out = []
    if any(test.fresh.marker(p, cut, trial.RESET).exists() for p in test.exam.PANELS):
        for p in test.exam.PANELS:
            if test.fresh.marker(p, cut, trial.RESET).exists():
                test.verify(p, cut)
        z = isolated(fresh_report)
        z.fresh, z.trial, z.fit = test.fresh, trial, test.fit
        out.extend(
            [
                "The repeated Original, Start and Four controls matched the previous experiment. "
                + note,
                "",
            ]
        )
        out.extend(z.generated(cut, z.teachers()))
    for p in (trial.REPLAY, trial.TOOLS):
        if trial.marker(p, cut, trial.RESET).exists():
            trial.verify(p, cut)
            z = isolated(paired.old.paired.transfer)
            z.trial = trial.engine(cut)
            z.fit = z.trial.fit
            out.extend(z.tools() if p == trial.TOOLS else z.logic(p))
    return out


def report():
    cuts = [c for c in fit.CUTS if fit.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"Each physical cut removes groups of {GROUP} channels. We fit the same eight gate and value rows using the earlier 120B votes. Four is the previous four-description alignment. Mean penalizes individual decisions with weak margins. Weakest gives more weight to large errors within a set of eight decisions under four descriptions. Preserve raises the target margin for decisions on which the intact student and teacher agreed. Reassign permutes that extra protection within task, rule and code. Damped applies a stronger weight penalty to Preserve.",
        "",
        "**Calibration only.** Training counts correct signs on all four descriptions of the examples used to fit the final file. All other prediction columns use four folds withholding whole scenarios in all descriptions. First and Second use one description each. Paired requires both, All four also requires the two recombinations. Flip and Stable count matched pairs, Sets all eight decisions and Codes all three output codes. These last four counts require all four descriptions. Each comparison sign is given the requested alphabet.",
        "",
        "There are 1,536 individual decisions, 768 pairs of each kind, 384 sets and 128 groups of codes. Each task has one quarter of those counts. Intact is the number of correct generated replies by the wider student on the first description alone. Kept counts those same decisions with correct signs on all four descriptions. Gained and Lost use Four as reference on those intact successes. These are proxies for preservation. Actual teacher retention needs independent generation.",
        "",
    ]
    reference = None
    for c in cuts:
        out.extend(
            ["**Initial series.** Only Damped uses the strong penalty here.", ""]
        )
        out.extend(calibration(c))
        if test.fit.marker(c).exists():
            out.extend(
                [
                    "**Matched controls with strong weight regularization.** Preserve here reproduced the original Damped weights and scores exactly. The stronger setting was added after seeing overfitting on the first fold at 565 MB.",
                    "",
                ]
            )
            out.extend(calibration(c, test.fit))
            out.extend(independent(c))
        if paired.trial.marker(paired.test.words[1], c, fit.RESET).exists():
            if reference is None:
                reference = paired.words.teachers()["direct"][paired.words.JOINT][
                    "answer"
                ]
            out.extend(trace(c, reference))
    return out
