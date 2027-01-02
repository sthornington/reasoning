"""Aggregate strict decisions from the complete-response edit and the live retry."""

import dense_reasoning_actions as actions
import dense_reasoning_output_eval as run
import dense_three_action_exit_report as prior
from dense_channel_report import table
from followups import row

b, r, fit = run.b, run.r, run.fit
live = actions.live
q = b.q
ANCHOR = "can-the-last-projection-learn-complete-teacher-replies"
TOTAL = "Panel/Model/Forms/Calls/Tokens/Limit/Seconds/Right/Teacher right/Kept/Lost/Pairs/Teacher pairs/Kept/Lost"


def milestones():
    yield from actions.milestones()
    yield fit.DONE


def live_results(assessment):
    totals, details, matches = [], [], []
    cohort = b.test.cohort()
    values = {}
    teacher = {}
    for s in b.FORMS:
        trial = live.trial(s)
        if not trial.marker(live.MODE).exists():
            break
        values[s] = trial.checked(live.MODE)
        teacher[s] = cohort.reference(s).checked(b.LONG)
        score, detail, _ = assessment(
            "live reserve", tuple(values), cohort.panel, values, teacher
        )
        totals.append(score)
        details.extend(detail)
        direct = live.v.opened(b.stage(live.ROLE, s), b.DIRECT)
        longer = live.v.opened(live.n.native(live.ROLE).stage(live.ROLE, s), live.MODE)
        actual = live.v.opened(trial, live.MODE)
        if (
            len(actual) != 288
            or actual.keys() != longer.keys()
            or actual.keys() != direct.keys()
        ):
            raise ValueError("Unmatched live inputs")
        mismatch, changed = 0, 0
        for key, item in actual.items():
            reply, _, n = live.v.decide(direct[key], longer[key])
            mismatch += int((reply[0], n, reply[2]) != tuple(item))
            changed += int(reply[0] != item[0])
        matches.append(row(s, len(actual), mismatch, changed, len(values[s][2])))
    if not totals:
        return []
    return [
        "**Live fallback with earned observations.** [Protocol](ACTIVATIONS.md#can-a-short-reply-rescue-an-unfinished-decision).",
        "",
        "Only completed wordings appear here. Totals and strict pair losses are cumulative. The first pass allows 744 tokens and the optional direct retry 24. Calls count logical turns, tokens include both passes and elapsed time includes the extra prompt work. Compare each opening with the replay on text, token count and stop flag.",
        "",
        *table(
            "Form/Opening turns/Any difference/Different text/Earned follow-ups",
            matches,
            1,
        ),
        *table(TOTAL.split("/", 1)[1], totals, 1),
        *table(
            "Model/Forms/Skill/Teacher pairs/Kept/Wrong move/Wrong answer/Limit/Other format",
            details,
            3,
        ),
    ]


def output_trials(assessment):
    if not fit.DONE.exists():
        return []
    initial = fit.checked()
    done = run.checked() if run.DONE.exists() else None
    stats, margins, totals, details, changes = [], [], [], [], []
    paired_parser = []
    for arm in fit.ARMS:
        entry = initial["arms"][arm]
        actual = done["edits"][arm]["training"] if done else ("pending", "pending")
        stats.append(row(arm, f"{entry['norm']:.5f}", *entry["training"], *actual))
    if done:
        for test in (r.VERIFY, r.REPEAT):
            base = done["swaps"][test]["base"]

            def measure(kind, arm, vals, ref=base, panel=test):
                deltas = [v - u for v, u in zip(vals, ref, strict=True)]
                margins.append(
                    row(
                        panel,
                        kind,
                        arm,
                        len(deltas),
                        f"{sum(deltas) / len(deltas):.5f}",
                        sum(v > 0 for v in deltas),
                    )
                )

            for key in r.ORDER:
                measure("swap", key, done["swaps"][test][f"{fit.SITE}-{key}"])
            for key in fit.ARMS:
                measure("edit", key, done["edits"][key][test])
        for panel in run.PANELS:
            cohort = run.cohort(panel)
            teacher = {s: cohort.reference(s).checked(b.LONG) for s in b.FORMS}
            goal = prior.outcomes(teacher, b.FORMS, q.N)[1]

            def parsed(items, sample=cohort):
                responses = {
                    s: actions.replay(sample.panel(s), items[s]) for s in b.FORMS
                }
                return prior.outcomes(responses, b.FORMS, q.N)[1]

            parsed_goal = parsed(teacher)
            after = {}
            groups = {}
            for key in ("original", *fit.ARMS):
                values = {
                    s: (
                        run.original(panel, s)
                        if key == "original"
                        else run.stage(panel, key, s).checked(b.DIRECT)
                    )
                    for s in b.FORMS
                }
                a, d, _ = assessment(key, b.FORMS, cohort.panel, values, teacher)
                totals.append(row(panel)[:-1] + a)
                details.extend(row(panel)[:-1] + v for v in d)
                groups[key] = prior.outcomes(values, b.FORMS, q.N)[1] & goal
                after[key] = parsed(values) & parsed_goal
            for key in ("original", fit.SHUFFLE, fit.RANDOM, fit.WORDS):
                changes.append(
                    row(
                        panel, key, *prior.difference(groups[key], groups[fit.FIT], q.N)
                    )
                )
                paired_parser.append(
                    row(panel, key, *prior.difference(after[key], after[fit.FIT], q.N))
                )
    return [
        f"**Can the last projection learn complete teacher replies?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        f"On the teacher training prefixes, before editing the student had {initial['base'][0]} of 408 desired content tokens and {initial['base'][1]} of 336 desired stops above all rivals. Predictions replay the estimated final residual with updated weights. Actual uses another full pass after installing the saved columns. Both provide the preceding teacher tokens. Only free generation below measures decisions.",
        "",
        *table(
            "Fit/Change norm/Predicted content/Predicted stops/Actual content/Actual stops",
            stats,
            1,
        ),
        *table("Set/Intervention/Group/Pairs/Mean margin change/Positive", margins, 3),
        *table(TOTAL, totals, 2),
        *table("Panel/Complete relative to/Both/Gained/Lost/Net/Low/High", changes, 2),
        *table(
            "Panel/Complete relative to with identical final action parsing/Both/Gained/Lost/Net/Low/High",
            paired_parser,
            2,
        ),
        *table(
            "Panel/Model/Forms/Skill/Teacher pairs/Kept/Wrong move/Wrong answer/Limit/Other format",
            details,
            4,
        ),
    ]


def report(assessment):
    return [*live_results(assessment), *actions.report(), *output_trials(assessment)]
