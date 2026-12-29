"""Family-level matched results for the new four-person logic transfer study."""

import math
import random

import rule_factor_report as factors
import rule_structure as m
from followups import row


def analyze(rows, panel=m):
    # One family contains four prompts in each form. Preserve that order.
    result = {
        form: {"answers": set(), "pairs": set(), "sets": set(), "replies": {}}
        for form in panel.FORMS
    }
    for q, v in zip(panel.questions(), rows, strict=True):
        if q.uid != v["uid"]:
            raise ValueError("Misaligned prompt")
        _, index, form, flip, three = q.uid.split("-")
        key = int(index), int(flip), int(three)
        item = result[form]
        guess = v["pred"].strip().casefold() if v["done"] else ""
        valid = {name.casefold() for name in m.f.names.roles(q.prompt)}
        if (guess == q.answer.casefold()) != v["correct"]:
            raise ValueError("Wrong answer score")
        if guess in valid:
            item["replies"][key] = guess
        if v["correct"]:
            item["answers"].add(key)
    for value in result.values():
        value["pairs"] = {
            (i, p)
            for i in range(m.N)
            for p in (0, 1)
            if all((i, p, t) in value["answers"] for t in (0, 1))
        }
        value["sets"] = {
            i for i in range(m.N) if all((i, p) in value["pairs"] for p in (0, 1))
        }
    return result


def interval(delta):
    if len(delta) != m.N:
        raise ValueError("Resample whole families")
    rng = random.Random(892681)
    trials = sorted(sum(rng.choices(delta, k=m.N)) for _ in range(4000))
    return f"{trials[100]:+d} to {trials[-101]:+d}"


def common(values, field):
    return set.intersection(*(v[field] for v in values.values()))


def transfer(values):
    ref = values[m.FORMS[0]]
    totals = []
    for form in m.FORMS[1:]:
        other = values[form]
        same = sum(
            ref["replies"].get(i) == guess for i, guess in other["replies"].items()
        )
        totals.extend(
            [
                same,
                len(ref["answers"] & other["answers"]),
                len(ref["answers"] - other["answers"]),
                len(other["answers"] - ref["answers"]),
            ]
        )
    return [*totals, len(common(values, "answers")), len(common(values, "sets"))]


def compare(base, candidate):
    a, b = base["sets"], candidate["sets"]
    delta = [int(i in b) - int(i in a) for i in range(m.N)]
    return [
        len(candidate["answers"] - base["answers"]),
        len(base["answers"] - candidate["answers"]),
        len(b - a),
        len(a - b),
        interval(delta),
    ]


def teacher(ref, trial, old):
    a, b = ref["answers"], trial["answers"]
    return [
        len(a),
        len(a & b),
        len(a - b),
        len(b - a),
        len(ref["pairs"]),
        len(ref["pairs"] & trial["pairs"]),
        len(ref["sets"]),
        len(ref["sets"] & trial["sets"]),
        len(a & (b - old["answers"])),
        len(a & (old["answers"] - b)),
    ]


def solved(panel, field):
    return {(form, key) for form, v in panel.items() for key in v[field]}


def budget_conservation(panels):
    direct = panels.get((m.SHORT, "teacher"))
    longer = panels.get((m.LONG, "teacher"))
    if not direct or not longer:
        return []
    universe = {
        (form, (i, polarity))
        for form in direct
        for i in range(m.N)
        for polarity in (0, 1)
    }
    short, long = solved(direct, "pairs"), solved(longer, "pairs")
    groups = (short & long, long - short, short - long, universe - short - long)
    rows = []
    for (budget, k), panel in panels.items():
        pairs = solved(panel, "pairs")
        if panel.keys() != direct.keys() or not pairs <= universe:
            raise ValueError("Unmatched instruction pairs")
        rows.append(
            row(
                budget,
                m.r.MODELS[k],
                len(pairs),
                *(len(pairs & group) for group in groups),
                len(long - pairs),
            )
        )
    return [
        "Which pairs did the teacher solve only with more time? Group each pair by the teacher’s two observed outcomes, then count how many pairs each model solved in each group. Match the exact problem, clue form and polarity. The two teacher runs also differ in deliberation policy. The groups describe these runs and reuse the same twelve problems.",
        "",
        row(
            "Tokens",
            "Model",
            f"Pairs /{len(universe)}",
            *(
                f"{label} /{len(group)}"
                for label, group in zip(
                    ("Both", "768 only", "24 only", "Neither"), groups, strict=True
                )
            ),
            f"Missed from 768 /{len(long)}",
        ),
        "|---:|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def totals(panel, base):
    values = []
    for field in ("answers", "pairs", "sets"):
        successes = solved(panel, field)
        if base is None:
            values.extend((len(successes), "–", "–"))
        else:
            earlier = solved(base, field)
            values.extend(
                (len(successes), len(successes - earlier), len(earlier - successes))
            )
    return [*values, len(common(panel, "pairs")), len(common(panel, "sets"))]


def refit_comparison(panels):
    rows = []
    for (budget, name), panel in panels.items():
        base = panels.get((budget, m.f.BOTH))
        if name not in m.r.REFITS or not base:
            continue
        for form, item in panel.items():
            counts = []
            for field in ("answers", "pairs", "sets"):
                old = base[form][field]
                new = item[field]
                counts.extend([len(old), len(new), len(new - old), len(old - new)])
            rows.append(row(budget, m.r.MODELS[name], form, *counts))
    if not rows:
        return []
    return [
        "Compare each new edit directly with the previous combined refit on the same questions. Each group of four columns gives the previous count, new count, individual gains and individual losses. A set requires both instructions under both clue polarities.",
        "",
        "| Tokens | Model | Form | Prior /48 | Answers | Gain | Loss | Prior /24 | Pairs | Gain | Loss | Prior /12 | Sets | Gain | Loss |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def budget_row(label, panel, ref, original, states):
    if len(states) != 144 or set(states) - {"limit", "closed", "early"}:
        raise ValueError("Missing or invalid deliberation boundary")

    fields = []
    for task in ("answers", "pairs"):
        teacher = solved(ref, task)
        before = solved(original, task) & teacher
        after = solved(panel, task) & teacher
        fields += [len(teacher), len(after), len(after - before), len(before - after)]
    return row(
        label,
        states.count("closed"),
        states.count("limit"),
        states.count("early"),
        len(solved(panel, "replies")),
        *fields,
    )


def report():
    scores = {}
    outcomes = {}
    boundaries = {}
    results, rewrites, retained, costs = [], [], [], []
    for budget in (m.SHORT, m.LONG):
        for k in (*m.FILES, *m.r.REFITS):
            if not m.marker(k, budget).exists():
                continue
            data, _ = m.checked(k, budget)
            panel = analyze(data["rows"])
            scores[budget, k] = panel
            if budget == m.SHORT:
                outcomes[k] = [v["correct"] for v in data["rows"]]
            elif k != "teacher":
                boundaries[k] = [
                    state for _, batch in data["calls"] for _, state in batch
                ]
            label = m.r.MODELS[k]
            rewrites.append(row(budget, label, *transfer(panel)))
            secs = (
                data["seconds"]
                if budget == m.SHORT
                else sum(c[0] for c in data["calls"])
            )
            memory = sum(data["buffers"].values())
            if not math.isfinite(memory) or (k != "teacher" and memory <= 0):
                raise ValueError("Missing buffers")
            costs.append(
                row(
                    budget,
                    label,
                    sum(x["length"] for x in data["rows"]),
                    sum(not x["done"] for x in data["rows"]),
                    f"{secs:.1f}",
                    f"{memory:,.1f}" if k != "teacher" else "–",
                )
            )
    if not scores:
        return []
    overall = []
    for (budget, k), panel in scores.items():
        label = m.r.MODELS[k]
        overall.append(
            row(budget, label, *totals(panel, scores.get((budget, m.r.BASE))))
        )
        for form, v in panel.items():
            a = v["answers"]
            old = scores.get((budget, m.f.g.ONE))
            comparison = compare(old[form], v) if old else ["–"] * 5
            results.append(
                row(
                    budget,
                    label,
                    form,
                    sum(t == 0 for _, _, t in a),
                    sum(t == 1 for _, _, t in a),
                    len(v["pairs"]),
                    len(v["sets"]),
                    *comparison,
                )
            )
            if k == "teacher" or not old:
                continue
            for b in sorted({budget, m.LONG}):
                if (ref := scores.get((b, "teacher"))) is not None:
                    retained.append(
                        row(b, budget, label, form, *teacher(ref[form], v, old[form]))
                    )
    lines = [
        "### Does the same decision survive a change in clue structure?",
        "",
        "The first table compares free answers with the 2.69B recipient at the same budget. An instruction pair requires both answers with fixed clues. Each set requires both instruction pairs after reversing the clues. The final two columns require the same success in all three forms. Counts reuse the same twelve underlying problems.",
        "",
        "| Tokens | Model | Right /144 | Gain | Loss | Pairs /72 | Gain | Loss | Sets /36 | Gain | Loss | Shared pairs /24 | Shared sets /12 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *overall,
        "",
        *budget_conservation(scores),
        *refit_comparison(scores),
        "Each student answers without a shortlist on [twelve fresh problems](ACTIVATIONS.md#will-the-logic-edit-survive-equivalent-and-structurally-different-clues). Pairs uses the familiar two-name statements. Complement reverses negations and lists the other names. Mixed moves one name between two statements, keeping each candidate’s total fixed. One and Three count correct names for each instruction. Both requires both instructions on the same clues. Whole also requires both clue polarities. Changes are relative to Gate for one on the same questions. The descriptive 95% interval resamples twelve families for the difference in complete problems. It is unreliable for sparse outcomes, particularly when no changes occur.",
        "",
        "| Tokens | Model | Clues | One /24 | Three /24 | Both /24 | Whole /12 | Answers gained | Lost | Whole gained | Lost | Net whole 95% interval |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *results,
        "",
        "Compare each rewrite to the original wording. Same requires the same valid name, including a repeated mistake. Right requires both answers correct. Lost and gained count changed correctness. All three counts correct answers shared by all versions. Complete requires all twelve answers to one underlying problem.",
        "",
        "| Tokens | Model | Same complement | Right | Lost | Gained | Same mixed | Right | Lost | Gained | All three /48 | Complete /12 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rewrites,
        "",
        *factors.component_table(outcomes),
    ]
    if retained:
        lines.extend(
            [
                "Compare teacher and student on identical questions. Extra counts student successes outside the teacher’s correct answers. The final columns compare the same teacher successes against Gate for one at the student’s budget. The 768-token teacher uses native deliberation and the longer student policy reserves room for a final answer.",
                "",
                "| Teacher tokens | Student tokens | Model | Clues | Teacher right | Kept | Lost | Extra | Teacher pairs | Kept | Teacher whole | Kept | Gained | Lost |",
                "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *retained,
                "",
            ]
        )
    lines.extend(
        [
            "Generation time is batched across all 144 questions and excludes loading. Buffers are server allocations. Limits count responses without a completed answer.",
            "",
            "| Budget | Model | Generated tokens | Limits | Seconds | Buffers MiB |",
            "|---:|---|---:|---:|---:|---:|",
            *costs,
            "",
        ]
    )
    if boundaries and (m.LONG, "teacher") in scores and (m.LONG, m.r.BASE) in scores:
        lines.extend(
            [
                "### Did longer answers preserve the same teacher decisions?",
                "",
                "All runs allow 768 tokens. The teacher controls its own stopping. For students, Closed counts a voluntary end of deliberation. Limit counts using all 741 work tokens. Early counts stopping without closing the work field. The controller supplies the answer boundary in the last two cases. Valid counts replies naming one of the four candidates. Gains and losses compare the same teacher successes against the starting 2.69B student at this budget.",
                "",
                "| Student | Closed | Limit | Early | Valid /144 | Teacher answers | Kept | Gain | Loss | Teacher pairs | Kept | Gain | Loss |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *(
                    budget_row(
                        m.r.MODELS[k],
                        scores[m.LONG, k],
                        scores[m.LONG, "teacher"],
                        scores[m.LONG, m.r.BASE],
                        states,
                    )
                    for k, states in boundaries.items()
                ),
                "",
            ]
        )
    return lines
