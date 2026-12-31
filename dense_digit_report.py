"""Compare predicted intrusions, missed time limits and valid complete answers."""

from types import SimpleNamespace

import dense_action_report as actions
import dense_clutter_report as context
import dense_digit_trial as run
import dense_request_report as requests
from followups import row

fit, t = run.fit, run.t
START = "**Does a verdict interrupt the citation?**"


def compare(flags, timeout, invalid):
    predicted = {j for j, p in enumerate(flags) if p}
    if not timeout <= invalid or any(not 0 <= i < len(flags) for i in invalid):
        raise ValueError("Impossible failure set")
    return [
        len(predicted),
        len(timeout),
        len(timeout & predicted),
        len(predicted - timeout),
        len(timeout - predicted),
        len(invalid),
        len(invalid & predicted),
        len(predicted - invalid),
        len(invalid - predicted),
    ]


def outcomes(z):
    scored = [
        t.b.cases.score(q, r, 24) for q, r in zip(t.b.cases.cases(), z, strict=True)
    ]
    train, test = scored[:160], scored[160:]
    timeouts = {j for j, r in enumerate(z[:160]) if not r[2]}
    invalid = {j for j, r in enumerate(train) if not r[0]}
    good = t.b.cases.assess(z, 24)
    return (
        timeouts,
        invalid,
        [
            sum(v[2] for v in train),
            sum(not r[-1] for r in z[160:]),
            sum(bool(r[0]) for r in test),
            sum(r[1] for r in test),
            sum(r[2] for r in test),
            sum(i[0] >= 8 for i in good["groups"]),
        ],
    )


def report():
    predictions, trained, tests, fit_rows, other = [], [], [], [], []
    for k in fit.FILES:
        if not fit.marker(k).exists():
            continue
        doc = fit.checked(k)
        study = run.stage(k)
        parent = fit.control.stage(k)
        for arm, flags in doc["flags"].items():
            predictions.append(
                row(
                    k,
                    arm,
                    flags.count(2),
                    flags.count(6),
                    sum(i not in (0, 2, 6) for i in flags),
                    sum(bool(i) for i in flags),
                )
            )
        for arm, edit in doc["edits"].items():
            fit_rows.append(
                row(
                    k,
                    arm,
                    *(
                        f"{edit[key]:.6f}"
                        for key in ("guard", "rounding", "drift", "rmse")
                    ),
                    f"{doc['relative']:.4f}",
                )
            )
        for arm in (parent.joint, fit.base.TEACHER, *fit.ARMS):
            ref = (
                parent.action
                if arm == parent.joint
                else parent
                if arm == fit.base.TEACHER
                else study
            )
            if not ref.marker(k, arm, t.BOUND).is_file():
                continue
            _cfg, d, _ = ref.checked(k, arm, t.BOUND)
            timeouts, invalid, rest = outcomes(d["trials"][t.FIRST]["rows"])
            flags = doc["flags"][parent.joint if arm == fit.RESET else arm]
            trained.append(row(k, arm, *compare(flags, timeouts, invalid)))
            tests.append(row(k, arm, *rest))
        for panel in t.PANELS:
            other.extend(
                s.replace(
                    "after the tool correction", "after protecting citation digits"
                )
                for s in requests.runs(panel, study)
            )
        score = fit.cap.parent.isolated(actions)
        score.request = SimpleNamespace(f=study.f, trial=study)
        other.extend(score.unrelated(study.stages()[1], True))
    if not predictions:
        return []
    lines = [
        START
        + " [Replay the nine subsequent positions](ACTIVATIONS.md#can-two-protected-digits-prevent-a-verdict-from-interrupting-a-citation) after Joint's opening on each of 160 training histories. Compare the larger of YES and NO with the required continuation, using the separately recorded earlier features. Count the first predicted interruption for each history. Card and Measurement are the first digits of those fields. Teacher denotes a student fitted to the teacher verdict.",
        "",
        "| File | Rule | Card | Measurement | Elsewhere | Total |",
        "|---|---|---:|---:|---:|---:|",
        *predictions,
        "",
        "Compare the flags with generated training replies. Correct flags, false alarms and missed failures appear separately for timeouts and for all invalid replies. The timeout test on Peak was specified in advance. The invalid response comparison is exploratory.",
        "",
        "| File | Rule | Flagged | Timeout | Correct | False | Missed | Invalid | Correct | False | Missed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *trained,
        "",
        "First-digits cancels the new verdict write at the first digit of both fields. Later-digits changes the second digit of each. The updates occupy two previously unused slots. Guard covers protected scores. Drift measures other monitored scores. RMSE measures remaining changes to verdict logits at targeted positions. Relative is the norm of the opening feature discrepancy between captures divided by the norm in the later pass.",
        "",
        "| File | Rule | Guard | Rounding | Drift | RMSE | Relative |",
        "|---|---|---:|---:|---:|---:|---:|",
        *fit_rows,
        "",
        "Training counts complete correct replies on 160 questions. All subsequent counts use the 80 development checks on four different exhibits. The deliberating 120B teacher got all 80 right.",
        "",
        "| File | Rule | Training | Timeout | Valid | Cited | Correct | Groups /20 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *tests,
        "",
        *other,
    ]
    if any(v.marker.is_file() for v in run.heldout()):
        lines.extend(context.fresh(run.fresh()))
    return lines
