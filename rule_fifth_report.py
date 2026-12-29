"""Aggregate exact paired successes without exposing queries or answers."""

import rule_fifth as f
from followups import row
from signed_transfer import answers
from timed_report import change


def result(prompt, budget, gate, cases, base, teacher):
    values = ["–"] * 6
    if teacher is not None:
        old, new = base & teacher, cases & teacher
        values = [len(teacher), len(new), len(teacher - new), *change(old, new)]
    return row(prompt, budget, gate, len(cases), *change(base, cases), *values)


def report():
    results = []
    usage = []
    for budget, files in ((768, f.LONG), (24, f.SHORT)):
        if not f.marker("original", budget).exists():
            continue
        target = None
        if f.marker("teacher", budget).exists():
            target = answers(f.questions(), f.checked("teacher", budget)["rows"])
        baseline = {}
        for gate in files:
            if not f.marker(gate, budget).exists():
                continue
            data = f.checked(gate, budget)
            arm = data["modes"]["10"]
            if budget == 768:
                groups = {"Calculation": arm["scores"]}
                count = sum(x[2] for x in data["work"]) + sum(arm["lengths"])
                elapsed = data["seconds"] + arm["seconds"]
            else:
                groups = arm["scores"]
                count = arm["tokens"]
                elapsed = arm["seconds"]
            for key, flags in groups.items():
                solved = f.t.e.pairs(flags)
                if gate == "original":
                    baseline[key] = solved
                results.append(result(key, budget, gate, solved, baseline[key], target))
            usage.append(
                row(
                    gate,
                    budget,
                    count,
                    f"{elapsed:.2f}",
                    f"{sum(data['buffers'].values()):,.2f}",
                )
            )
    if not results:
        return []
    return [
        "### Did the same gate help on new name sets?",
        "",
        "The [fifth logic panel](ACTIVATIONS.md#will-the-frozen-gate-transfer-to-a-fifth-logic-panel) uses twelve new groups of four names with the same generator and three clue formats. Both replies have to match in full on each of 72 pairs. The primary comparison is the change on the teacher's successes at 768 tokens. All student runs double the same 24 up responses for the first answer token only. Restore repeats the original file. Brief and extended ask the same questions without work. The latter closes the work field immediately.",
        "",
        "Each teacher comparison uses the same total token budget. The 24-token teacher uses its ordinary brief instruction. The two sets of gains and losses compare with the original student, first overall and then on teacher successes alone. Descriptive 95% intervals resample the twelve groups of names. Dashes mean the corresponding teacher measurement is pending.",
        "",
        "| Prompt | Budget | Gate | Correct | Gains | Losses | Interval | Teacher | Kept | Missed | Gains | Losses | Interval |",
        "|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
        *results,
        "",
        "Timings exclude loading and include calculations where applicable. Short runs combine two presentations of 144 questions. The 768-token runs use one presentation.",
        "",
        "| File | Budget | Tokens | Seconds | GPU buffers MiB |",
        "|---|---:|---:|---:|---:|",
        *usage,
        "",
    ]
