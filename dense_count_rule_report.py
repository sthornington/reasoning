"""Aggregate behavior when target count, clue signs, or both change."""

from collections import Counter

import dense_count_rule_trial as trial
import dense_parallel_report as parallel
from followups import row
from width_study import read

g = trial.g
TITLE = "### Does changing one rule token change the answer?"
METRICS = (
    "groups",
    "count",
    "equivalent",
    "one",
    "three",
    "three-highest",
    "four-possible",
)
TEACHER = "120B"


def measure(qs, answers):
    if len(answers) != len(qs) or len(qs) % 4:
        raise ValueError("Incomplete quartet")
    scores = {k: set() for k in METRICS}
    counts = {k: Counter() for k in g.CLASSES}
    for j in range(0, len(qs), 4):
        cases = qs[j : j + 4]
        totals = counts[cases[0].domain]
        choices = []
        for i, q in enumerate(cases):
            value = answers[j + i]
            people = [z.casefold() for z in q.names]
            pred = people.index(value) if value in people else -1
            choices.append(pred)
            if pred < 0:
                totals["missing"] += 1
                continue
            offered = q.scores[pred]
            if max(q.scores) != q.required:
                totals["nonmax"] += 1
                totals["max"] += int(offered == max(q.scores))
            if offered == q.required:
                scores["one" if q.required == 1 else "three"].add(j + i)
                if q.domain == g.FOUR and q.required == 3:
                    condition = (
                        "four-possible" if max(q.scores) == 4 else "three-highest"
                    )
                    scores[condition].add(j + i)
        correct = [answers[j + i] == q.answer.casefold() for i, q in enumerate(cases)]
        if all(correct):
            scores["groups"].add(j)
        for name, links in (
            ("count", ((0, 1), (2, 3))),
            ("equivalent", ((0, 3), (1, 2))),
        ):
            for a, b in links:
                if correct[a] and correct[b]:
                    scores[name].add(j + a)
                if choices[a] >= 0 and choices[b] >= 0:
                    totals[name + "-both"] += 1
                    totals[name + "-same"] += int(choices[a] == choices[b])
    return scores, counts


def lines(all_results):
    gold = all_results[TEACHER][0]
    summary, detail, changes = [], [], []
    for file, (scores, counts) in all_results.items():
        summary.append(row(file, *(len(scores[k]) for k in METRICS)))
        for group, values in counts.items():
            detail.append(
                row(
                    file,
                    group,
                    values["missing"],
                    *(
                        f"{values[z + '-same']}/{values[z + '-both']}"
                        for z in ("count", "equivalent")
                    ),
                    f"{values['max']}/{values['nonmax']}",
                )
            )
        if file == TEACHER:
            continue
        against = (
            [None]
            if file == trial.z.START or trial.z.START not in all_results
            else [trial.z.START]
        )
        if file == trial.z.SWAP:
            against.extend(
                k
                for k in (trial.z.SELF, trial.z.WRONG, trial.z.ORACLE)
                if k in all_results
            )
        for base in against:
            for key in METRICS:
                successes = gold[key]
                kept = scores[key] & successes
                gained = lost = "–"
                if base:
                    old = successes & all_results[base][0][key]
                    gained, lost = len(kept - old), len(old - kept)
                changes.append(
                    row(
                        file,
                        base or "–",
                        key,
                        len(successes),
                        len(kept),
                        len(successes - kept),
                        gained,
                        lost,
                    )
                )
    parts = [
        "| Model | Groups /56 | Count pairs /112 | Equivalent pairs /112 | One /112 | Three /112 | Three highest /28 | Four possible /28 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *summary,
        "",
        "For each class of 112 questions, Missing includes noncandidate, unfinished and unstable responses. Same gives the number of times the same name was chosen on both questions among pairs of legal answers. High gives the fraction of legal choices that maximize the truth count among problems where the target differs from that maximum. The equivalent pairs have the same correct name. The count pairs require a change of name.",
        "",
        "| Model | Class | Missing | Same on count | Same on equivalent | High |",
        "|---|---|---:|---:|---:|---:|",
        *detail,
        "",
    ]
    if changes:
        parts.extend(
            [
                "Gains and losses refer only to decisions the teacher solved. Each row compares identical cases with the indicated baseline.",
                "",
                "| Model | Baseline | Metric | Teacher | Kept | Missing | Gained | Lost |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *changes,
                "",
            ]
        )
    return parts


def report():
    if not g.INPUTS.exists():
        return []
    panel = g.study()
    qs = panel[0]
    text = [
        TITLE,
        "",
        "A group has four problems. With the same clues, ask which of four people would make exactly one statement true and which would make exactly three true. Only one input token changes in every such pair. Negate all four clues and ask both questions again. The two correct names must exchange places. Each answer is generated independently. We locked 56 groups before training and withheld all 224 questions from fitting.",
        "",
        "Half the groups have truth counts of one, two, two and three. The remaining groups have four distinct counts. In those groups compare asking for three when three is the highest possible count with asking for three after reversing all clues when someone else makes four statements true. The names and clues also differ between those conditions, which limits causal interpretation. Each position supplies the correct answer equally often.",
        "",
    ]
    if not g.TEACHER.exists():
        return text + ["The independent 120B test is pending.", ""]
    result = {TEACHER: measure(qs, g.teacher(panel))}
    logs = []
    for arm in trial.ARMS:
        if trial.marker(arm).exists():
            cfg, answers, records = trial.checked(arm, panel)
            result[arm] = measure(qs, answers)
            unstable = sum(bool(n) for n in records[trial.b.CHANGED]["divergence"])
            for mode in trial.p.ORDERS:
                logs.append(
                    row(
                        arm,
                        mode,
                        unstable,
                        f"{cfg['bytes']:,}",
                        *parallel.cost(records[mode]),
                    )
                )
    calls = read(g.TEACHER)["data"]["calls"]
    text.extend(
        [
            f"The teacher controlled its own stopping within 768 tokens. It used {sum(n for _, batch in calls for n, _ in batch):,} tokens in {sum(elapsed for elapsed, _ in calls):,.2f} seconds. Students use the same budget and reserve a final answer. A disagreement in the work path or stopping point between orders disqualifies a student answer.",
            "",
            *lines(result),
        ]
    )
    if logs:
        text.extend(
            [
                "| File | Order | Changed paths | Bytes | Buffers MiB | Seconds | Tokens |",
                "|---|---|---:|---:|---:|---:|---:|",
                *logs,
                "",
            ]
        )
    return text
