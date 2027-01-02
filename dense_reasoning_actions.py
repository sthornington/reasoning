"""Keep strict scores and independently replay a last-turn command adapter."""

import dense_reasoning_live as live
import dense_reasoning_output_eval as output
import dense_reasoning_overlap as overlap
import dense_three_action_exit_report as prior
from dense_channel_report import table
from final_action import final_action
from followups import row

b, q = live.b, live.q
LEGAL = {q.PLAY: ("A", "B"), q.SEARCH: ("YES", "NO", "UNKNOWN")}
ANCHOR = "can-a-tool-read-the-decision-the-model-already-made"


def replay(panel, values):
    old, opening, follow, elapsed = values
    if q.score(panel, opening, follow) != old:
        raise ValueError("Mismatched decisions")
    mapping = {q.follow(v): v.skill for v in panel if v.move}
    new = []
    for request, (text, n, done) in zip(q.advance(panel, opening), follow, strict=True):
        clean = final_action(text, done, LEGAL[mapping[request]])
        new.append((clean, n, done))
    scores = q.score(panel, opening, new)
    for key, (legal, right) in old.items():
        if (
            legal != scores[key][0]
            or (right and not scores[key][1])
            or (key[0] not in LEGAL and scores[key] != old[key])
        ):
            raise ValueError("Unsafe replay")
    return scores, opening, new, elapsed


def assess(sample, name, cohort, values, teacher):
    forms = tuple(values)
    before = prior.outcomes(values, forms, q.N)
    after = {s: replay(cohort.panel(s), values[s]) for s in forms}
    updated = prior.outcomes(after, forms, q.N)
    original = prior.outcomes(teacher, forms, q.N)[1]
    ref = prior.outcomes(
        {s: replay(cohort.panel(s), teacher[s]) for s in forms}, forms, q.N
    )[1]

    def count(items, skill):
        return sum(v[0] == skill for v in items)

    rows = []
    for skill in q.INTERACTIVE:
        valid = 0
        changed = 0
        correct = 0
        for s in forms:
            cases = cohort.panel(s)
            openings = values[s][1]
            source = {q.follow(x): x for x in cases if x.move}
            for key, a, z in zip(
                q.advance(cases, openings), values[s][2], after[s][2], strict=True
            ):
                case = source[key]
                if case.skill != skill:
                    continue
                valid += 1
                if a != z:
                    changed += 1
                    correct += int(z[0].strip() == case.target)
        rows.append(
            row(
                sample,
                name,
                len(forms),
                skill,
                valid,
                changed,
                correct,
                changed - correct,
                count(before[0], skill),
                count(updated[0], skill),
                count(before[1], skill),
                count(updated[1], skill),
                count(ref, skill),
                count(updated[1] & ref, skill),
            )
        )
    return rows, row(
        sample,
        name,
        len(forms),
        len(before[1]),
        len(updated[1]),
        len(original),
        len(ref),
        len(before[1] & original),
        len(updated[1] & ref),
        len(ref - updated[1]),
    )


def milestones():
    for s in b.FORMS:
        yield live.trial(s).marker(live.MODE)
    yield output.DONE


def confirmed(other):
    if other and not output.repeat.DONE.exists():
        return
    cohort = output.repeat.cohort() if other else b.test.cohort()
    if not all(
        cohort.reference(s).marker(b.LONG).exists()
        and b.location(b.SMALL, s, b.DIRECT).exists()
        for s in b.FORMS
    ):
        return
    sample = "Repeat" if other else "Initial"
    full = {s: cohort.reference(s).checked(b.LONG) for s in b.FORMS}

    def compare(label, trial):
        return assess(sample, label, cohort, trial, {s: full[s] for s in trial})

    yield compare("120B", full)
    for arm, values in overlap.data(other):
        yield compare(arm, values)
    if output.DONE.exists():
        output.checked()
        key = output.OTHER if other else output.INITIAL
        for arm in output.fit.ARMS:
            yield compare(
                "fit " + arm,
                {s: output.stage(key, arm, s).checked(b.DIRECT) for s in b.FORMS},
            )
    if other:
        return
    available = {}
    for s in b.FORMS:
        trial = live.trial(s)
        if not trial.marker(live.MODE).exists():
            break
        available[s] = trial.checked(live.MODE)
        yield compare("live reserve", available)


def report():
    if not output.repeat.DONE.exists():
        return []
    details, totals = [], []
    for other in (False, True):
        for detail, total in confirmed(other):
            details.extend(detail)
            totals.append(total)
    return [
        f"**Can a tool read the decision the model already made?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Offline interface diagnostic. Keep the original openings, observations, token counts and stop flags. Only on a completed final tool turn, read the last whitespace-delimited word if it is the only standalone legal action anywhere in the reply. Otherwise keep the original reply unchanged. The rule has no access to the task, teacher or correct answer. Apply it equally to the teacher and the students. Strict results remain the primary comparison.",
        "",
        "All skills. Kept and lost compare the same interface on both models. Pairs require both versions in every listed wording. Live reserve rows are cumulative. A pair potentially saved by changing only the last step still requires a successful first move.",
        "",
        *table(
            "Panel/Model/Forms/Strict pairs/Parsed pairs/Strict teacher/Parsed teacher/Strict kept/Parsed kept/Parsed lost",
            totals,
            2,
        ),
        "Earned, changed, correct changes and wrong changes count individual follow-up turns across wordings. Right and pairs require success across all listed wordings. This test never generates an observation for a failed opening. Wrong changes count an extra command that the proposed parser would execute incorrectly.",
        "",
        *table(
            "Panel/Model/Forms/Skill/Earned/Changed/Correct changes/Wrong changes/Strict right/Parsed right/Strict pairs/Parsed pairs/Parsed teacher/Kept",
            details,
            4,
        ),
    ]
