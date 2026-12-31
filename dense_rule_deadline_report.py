"""Publish paired changes for each deadline and each independently run student."""

import re

import dense_opening_choice as choice
import dense_rule_deadline as m
import dense_start_report as start
import dense_turn
from followups import row
from width_study import read

d, g = start.d, m.g
TITLE = "### What if the teacher also reserves time for its answer?"


def classify(qs, answers, rows):
    classes = {k: set() for k in ("correct", "wrong name", "other", "unfinished")}
    for i, (q, answer, record) in enumerate(zip(qs, answers, rows, strict=True)):
        if not record[3]:
            kind = "unfinished"
        elif answer == q.answer.casefold():
            kind = "correct"
        elif answer in (x.casefold() for x in q.names):
            kind = "wrong name"
        else:
            kind = "other"
        classes[kind].add(i)
    return classes


def children(panel):
    for arm in d.ref.ARMS:
        if d.ref.marker(arm).exists():
            yield arm, d.ref.checked(arm, panel)[1]
    for arm in (d.w.m.FULL, d.w.m.OTHER):
        if d.rules.marker(arm).exists():
            yield arm, d.rules.checked(arm, panel)[1]
    for study in (d.w, dense_turn):
        for arm in study.ARMS:
            if d.marker(d.RULES, arm, study).exists():
                yield arm, d.checked(d.RULES, arm, panel, study)[1]


def mentions(q, text):
    words = set(re.findall(r"\w+", text.casefold()))
    found = {n.casefold() for n in q.names} & words
    if len(found) > 1:
        return "several"
    if not found:
        return "none"
    return "correct only" if q.answer.casefold() in found else "wrong only"


def unwrapped(names, text):
    """A post-hoc output-format control independent of the correct answer."""
    text = text.strip().casefold()
    for offered in names:
        name = offered.casefold()
        label = re.escape(name)
        if text == name:
            return name, "plain"
        if text == "\\boxed{" + name + "}":
            return name, "boxed"
        if re.fullmatch(label + r"\.?\s*(?:</think>|\[/think\])\s*" + label, text):
            return name, "repeated"
    return "", "other"


def envelopes(panel, before, after, students):
    def parse(scores):
        names, kinds = zip(
            *(unwrapped(q.names, x) for q, x in zip(panel[0], scores, strict=True)),
            strict=True,
        )
        return choice.v.cases(panel, names), kinds

    target = parse(after)[0]
    rows = []
    for label, scores in (
        ("teacher reserved", after),
        ("teacher original", before),
        *students,
    ):
        results, kinds = parse(scores)
        rows.append(
            row(
                label,
                kinds.count("boxed"),
                kinds.count("repeated"),
                len(results["answers"]),
                *(len(results[k] & target[k]) for k in choice.v.KEYS),
            )
        )
    return [
        "The format check below was designed after inspecting the teacher's outputs. Apply the same rule to every model. Accept a bare candidate, one candidate inside a math box, or exactly the same name on both sides of a closing work marker with an optional period before the marker. Allow no other words. The rule never consults the correct answer. Boxed and repeated count accepted forms whether correct or wrong. The final four columns count overlaps with the reserved teacher under this rule. All other tables retain strict scoring.",
        "",
        "| File | Boxed | Repeated | Correct | Shared answers | Shared changes | Shared equivalent | Shared groups |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def comparison(panel, before, after, extra, rows, students):
    v = choice.v
    a, b = (v.cases(panel, x) for x in (before, after))
    draws = v.samples(tuple(q.domain for q in panel[0][::4]))
    increments = []
    for name, step in zip(v.KEYS, (1, 2, 2, 4), strict=True):
        if name == "equivalent":
            ids = {j for j in range(224) if j % 4 < 2}
        else:
            ids = set(range(0, 224, step))
        if (a[name] | b[name]) - ids:
            raise ValueError("Unmatched deadline units")
        increments.append(row(name, *v.difference(a[name], b[name], ids, draws)))
    kinds = ["correct only", "wrong only", "several", "none"]
    errors = []
    for state in m.STATES:
        found = [mentions(panel[0][i], after[i]) for i in extra if rows[i][4] == state]
        errors.append(
            row(
                state,
                sum(z[4] == state for z in rows),
                len(found),
                *(found.count(k) for k in kinds),
            )
        )
    stable = {k: a[k] & b[k] for k in v.KEYS}

    def overlap(label, hits):
        return row(
            label,
            *(len(hits[k] & stable[k]) for k in v.KEYS),
            len(hits["answers"] & b["answers"]),
            len(hits["groups"] & b["groups"]),
        )

    retained = [overlap("teacher across both", stable)]
    diagnostics = list(students)
    for arm, scores in students:
        retained.append(overlap(arm, v.cases(panel, scores)))
    if all(d.rules.marker(k).exists() for k in (d.w.m.FULL, d.w.m.OTHER)):
        runs = [choice.observations(arm, panel) for arm in (d.w.m.FULL, d.w.m.OTHER)]
        retry = choice.combine(choice.RETRY, runs)[0]
        diagnostics.append(("retry", retry))
        possible = [
            q.answer.casefold() if q.answer.casefold() in (left[0], right[0]) else ""
            for q, left, right in zip(panel[0], *runs, strict=True)
        ]
        retained.extend(
            [
                overlap("retry", v.cases(panel, retry)),
                overlap("answer key per question", v.cases(panel, possible)),
            ]
        )
    return [
        "Changes below use the entire panel. Intervals in percentage points resample 56 complete groups within structural class 2,000 times. They describe question variation across these two runs. They do not measure decoding variability on repeated runs.",
        "",
        "| Unit | Total | Original | Reserved | Gained | Lost | Change | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        *increments,
        "",
        "For completed responses outside the required name format, count distinct candidate names appearing as whole words. A mention cannot earn credit. Closed means voluntary closure, limit means forced closure at the work cap, and early means stopping before closing the work.",
        "",
        "| Stop | Questions | Outside format | Correct only | Wrong only | Several | None |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *errors,
        "",
        "The first four columns of counts below use only successes repeated under both teacher deadlines. The last two use all successes under the reserved deadline. Retry is the previously defined rule on recorded attempts. The answer key row is an upper bound that picks the correct attempt independently on every question.",
        "",
        "| File | Repeated answers | Repeated changes | Repeated equivalent pairs | Repeated groups | Reserved answers | Reserved groups |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *retained,
        overlap("teacher reserved", b),
        "",
        *envelopes(panel, before, after, diagnostics),
    ]


def matched(panel, primary, secondary, students):
    a, b = (start.measure(d.RULES, panel, x) for x in (primary, secondary))
    rows = []
    for arm, answers in (("120B reserved", secondary), *students):
        scores = start.measure(d.RULES, panel, answers)
        for k, values in scores.items():
            rows.append(
                row(
                    arm,
                    k,
                    len(values),
                    len(a[k]),
                    len(a[k] & values),
                    len(b[k]),
                    len(b[k] & values),
                    len((b[k] - a[k]) & values),
                    len((a[k] - b[k]) & values),
                )
            )
    return [
        "Original and reserved give the two teacher denominators. The next column in each case gives the number also solved by the row model. New only and old only count overlap with teacher successes unique to the indicated deadline. Count and equivalent measure pairs. Groups require all four decisions.",
        "",
        "| Model | Test | Solved | Original | Kept | Reserved | Kept | New only | Old only |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not g.TEACHER.exists():
        return []
    panel = g.study()
    a = g.teacher(panel)
    primary = classify(panel[0], a, read(g.TEACHER)["data"]["rows"])
    parts = [
        TITLE,
        "",
        f"On 224 questions the teacher had {len(primary['correct'])} correct names, {len(primary['wrong name'])} incorrect names from the offered list, {len(primary['other'])} other completed replies and {len(primary['unfinished'])} unfinished replies. The [timing control](ACTIVATIONS.md#how-much-does-reserving-a-final-answer-change-the-teacher-comparison) gives the same teacher the student rule of 741 work positions, a three-token boundary and 24 final positions when it has yet to finish work. The original comparison remains in force.",
        "",
    ]
    if not m.DONE.exists():
        return parts + ["The matched teacher comparison is pending.", ""]
    answers, data = m.checked(panel)
    secondary = classify(panel[0], answers, data["rows"])
    recovered = len(primary["unfinished"] & secondary["correct"])
    lost = len(primary["correct"] - secondary["correct"])
    students = list(children(panel))
    return parts + [
        f"The rerun recovered {recovered} unfinished questions and lost {lost} original successes. It used {sum(r[2] for r in data['rows']):,} generated or supplied positions in {sum(data['seconds']):,.2f} seconds. Each run had its own decoding path.",
        "",
        "| Original outcome | Total | Now correct | Wrong name | Other | Unfinished |",
        "|---|---:|---:|---:|---:|---:|",
        *(
            row(k, len(items), *(len(items & v) for v in secondary.values()))
            for k, items in primary.items()
        ),
        "",
        *comparison(panel, a, answers, secondary["other"], data["rows"], students),
        *matched(panel, a, answers, students),
    ]
