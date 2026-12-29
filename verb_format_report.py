"""Matched changes to first actions, including both tool preference and argument."""

from statistics import mean

import verb_format as v
from followups import row

GROUPS = {(i, d): i // 2 for i in range(12) for d in (True, False)}


def summarize(cases, form):
    correct = {k: set() for k in v.STATES}
    starts = {k: set() for k in v.STATES}
    margins = {k: {} for k in v.STATES}
    for (i, d, state, style), (token, exact, gap, kind) in cases.items():
        if style != form:
            continue
        key = i, d
        margins[state][key] = gap
        if token:
            starts[state].add(key)
        if exact:
            correct[state].add(key)
    if any(group.keys() != GROUPS.keys() for group in margins.values()):
        raise ValueError("Missing crossed state")
    return correct, starts, margins


def contrast(before, after):
    a, _, prior = before
    b, _, post = after
    k = "wrong"
    out = v.s.r.vote.slots.transfer.compare_paths(b[k], a[k], GROUPS)
    delta = mean(post[k][q] - prior[k][q] for q in GROUPS)
    return [len(a[k]), len(b[k]), *out[1:], f"{delta:+.2f}"]


def totals(conditions):
    exact, starts, margins = conditions
    return [
        len(starts["wrong"]),
        len(exact["wrong"]),
        len(exact["measurement"]),
        len(exact["mismatch"]),
        len(exact["reading"]),
        len(set.intersection(*exact.values())),
        f"{mean(margins['wrong'].values()):+.2f}",
    ]


def tables(year, data):
    rows, deltas = [], []
    if "base" not in data:
        return rows, deltas
    for arm in ("1", "0", "3", "4"):
        baseline = {k: summarize(data["base"][arm], k) for k in v.FORMS}
        title = (v.YEARS[year], v.ARMS[arm])
        for form, style in v.FORMS.items():
            rows.append(row(*title, style, v.LAYOUTS["base"], *totals(baseline[form])))
            if form != "first":
                deltas.append(
                    row(
                        *title,
                        "Familiar",
                        style,
                        *contrast(baseline["first"], baseline[form]),
                    )
                )
            for layout in ("third", "reverse"):
                if layout not in data:
                    continue
                current = summarize(data[layout][arm], form)
                rows.append(row(*title, style, v.LAYOUTS[layout], *totals(current)))
                deltas.append(
                    row(
                        *title,
                        style,
                        v.LAYOUTS[layout],
                        *contrast(baseline[form], current),
                    )
                )
    return rows, deltas


def report():
    rows, deltas = [], []
    offsets, names = [], []
    for year in v.YEARS:
        data = {k: v.checked(year, k) for k in v.LAYOUTS if v.marker(year, k).exists()}
        a, b = tables(year, data)
        effects, args = details(year, data)
        offsets.extend(effects)
        names.extend(args)
        rows.extend(a)
        deltas.extend(b)
    if not rows:
        return []
    return [
        "### Is the database request sensitive to wording, card count or order?",
        "",
        "The [opening test](ACTIVATIONS.md#what-makes-the-database-request-disappear) changes wording or the displayed cards with the same underlying task. Each cell covers 24 questions. Lesson uses the wording used for the teacher demonstrations. Swapped reverses the original two cards. Extra card appends a third unrelated record. The original, input, output and both-copy conditions use one 2.69B model. All opening logits outside the two tool tokens must reproduce across output edits. We also replay the entire unedited answer after restoration.",
        "",
        "These are opening actions only. When both sources are missing, Token counts the database prefix and Both requires the complete database request with the right name. Card and Web each need one lookup. Reading requires the full verdict, card number and magnitude. All four requires the correct opening under all four conditions. Gap is the mean database minus web logit when both sources are missing. A positive gap can still lose to a third token.",
        "",
        "| Records | Copies | Wording | Display | Token | Both | Card | Web | Reading | All four | Gap |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Changes in exact database requests when both sources are missing. The reference always uses two cards with the indicated wording. Changing wording keeps the cards fixed. Positive and negative count pairs of months with more or fewer correct requests. The descriptive 95% interval resamples six pairs, keeping both comparison directions and linked exhibits together. Gap shift measures the change in mean database minus web score. Both years have been used for diagnosis.",
        "",
        "| Records | Copies | Reference wording | Change | Before | After | Gained | Lost | Net | Positive | Negative | Interval | Gap shift |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        *deltas,
        "",
        "With the original two cards, the next columns measure the mean change in database minus web score from Familiar to Lesson. Predict that shift for each pair of months using only readings on the other five pairs. Before and After are mean absolute changes on the 72 lookup prompts, before and after subtracting that prediction. This describes a pattern across cases. We never use the estimate to choose a reply.",
        "",
        "| Records | Copies | Card | Both | Web | Reading | Before | After |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *offsets,
        "",
        "Where did the database request fail after the right first token? These rows use both edited copies and the original two cards. Exact requires the verb and requested name alone. Extra adds text after that correct beginning. Target elsewhere contains the right name as a whole word in another position or format. Distractor names a supplied card without the requested name. Other names neither. Cutoff takes precedence over all text checks.",
        "",
        "| Records | Wording | Need | Token | Exact | Extra | Target elsewhere | Distractor | Other | Cutoff |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *names,
        "",
    ]


def preference(cases):
    """Predict changes from readings of other names, independently by linked month pair."""
    by = {k: [] for k in v.STATES}
    for i, d in GROUPS:
        for state in v.STATES:
            diff = cases[i, d, state, "lesson"][2] - cases[i, d, state, "first"][2]
            by[state].append((i // 2, diff))
    residuals = []
    slopes = []
    for group in range(6):
        predict = mean(x for g, x in by["reading"] if g != group)
        for state in v.STATES[:-1]:
            for g, x in by[state]:
                if g == group:
                    slopes.append(x)
                    residuals.append(x - predict)
    if len(slopes) != 72:
        raise ValueError("Need three held-out lookup states")
    return [mean(x for _, x in by[k]) for k in v.STATES] + [
        mean(abs(x) for x in values) for values in (slopes, residuals)
    ]


def arguments(items, trial):
    import re

    result = {
        (form, state): [0] * 7 for form in v.FORMS for state in ("measurement", "wrong")
    }
    for (key, q, _), (ids, (text, n, done)) in zip(
        items, trial["records"], strict=True
    ):
        _, _, state, form = key
        if (form, state) not in result or ids[0] != v.s.r.SELECT[0]:
            continue
        totals = result[form, state]
        totals[0] += 1
        words = set(re.findall("[a-z]+", text.casefold()))
        if not done:
            j = 6
        elif text.split() == ["FACT", q["name"]]:
            j = 1
        elif text.split()[:2] == ["FACT", q["name"]]:
            j = 2
        elif q["name"].casefold() in words:
            j = 3
        elif any(name.casefold() in words for name in q["others"]):
            j = 4
        else:
            j = 5
        totals[j] += 1
    return result


def details(year, data):
    if "base" not in data:
        return [], []
    doc = v.read(v.marker(year, "base"))["data"]
    if v.digest(doc) != v.read(v.marker(year, "base"))["digest"]:
        raise ValueError("Changed opening records")
    effects = [
        row(
            v.YEARS[year],
            v.ARMS[k],
            *[f"{x:+.2f}" for x in preference(data["base"][k])],
        )
        for k in v.ARMS
    ]
    args = arguments(v.items(year, "base"), doc["trials"]["1"])
    return effects, [
        row(
            v.YEARS[year],
            v.FORMS[form],
            "Card" if need == "measurement" else "Both",
            *values,
        )
        for (form, need), values in args.items()
    ]
