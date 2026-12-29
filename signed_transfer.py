"""Match counterfactual clue effects with unrestricted decisions on identical pairs."""

import rule_signed as gate
from followups import row

swaps = gate.swaps


def complete(flags):
    if len(flags) % 2 or any(type(v) is not bool for v in flags):
        raise ValueError("Expected complete decision pairs")
    return {i // 2 for i in range(0, len(flags), 2) if flags[i] and flags[i + 1]}


def answers(questions, records):
    by_id = {row["uid"]: row for row in records}
    if len(by_id) != len(records):
        raise ValueError("Repeated outcome")
    hits = []
    for i, q in enumerate(questions):
        if (
            q.uid not in by_id
            or q.uid[:-1] != questions[i ^ 1].uid[:-1]
            or not q.uid.endswith(f"-{i % 2}")
        ):
            raise ValueError("Unmatched question")
        v = by_id[q.uid]
        if (v["done"] and v["pred"].strip().casefold() == q.answer.casefold()) != v[
            "correct"
        ]:
            raise ValueError("Changed answer score")
        hits.append(v["correct"])
    return complete(hits)


def compare(values, teacher, base, trial):
    margin = values["Base"]
    specific = complete(
        [
            x - y > abs(x - z)
            for x, y, z in zip(
                margin,
                values["Reverse clues"]["Clues"],
                values["Equivalent"]["Clues"],
                strict=True,
            )
        ]
    )
    preferred = complete([x > 0 for x in margin])
    if not (teacher | base | trial) <= set(range(len(margin) // 2)):
        raise ValueError("Outcomes outside probe panel")
    ref = teacher & trial
    gained = ref - base
    lost = (teacher & base) - ref
    return [
        len(teacher),
        len(teacher & specific),
        len(teacher & preferred),
        len(teacher & specific & preferred),
        len(ref),
        len(ref & specific),
        len(ref & preferred),
        len(ref & specific & preferred),
        len(gained),
        len(gained & specific),
        len(lost),
        len(lost & specific),
    ]


def matched(data, original):
    rows = []
    for label, bench in swaps.PANELS.items():
        qs = swaps.cases(bench)

        def measured(k, budget, qs=qs, bench=bench):
            return answers(qs, bench.checked(k, budget)[0]["rows"])

        teacher = measured("teacher", 768)
        for budget in (24, 768):
            if not bench.marker(gate.f.BOTH, budget).exists():
                continue
            base = measured(gate.f.BOTH, budget)
            for k in (gate.f.BOTH, *gate.FILES):
                if not bench.marker(k, budget).exists():
                    continue
                refit = k == gate.f.BOTH
                values = original if refit else data["files"][k]["swaps"]
                hits = base if refit else measured(k, budget)
                rows.append(
                    row(
                        label,
                        budget,
                        gate.r.MODELS[k],
                        *compare(values[label], teacher, base, hits),
                    )
                )
    if not rows:
        return []
    return [
        "The [matched comparison](ACTIVATIONS.md#do-repaired-clue-effects-identify-the-decisions-that-survive) uses 48 pairs per panel from the first two wordings. The 120B teacher must solve both questions with 768 tokens. Sensitive requires reversing the clues to reduce the correct margin more than the absolute change under an equivalent rewrite, for each instruction. Preferred requires two correct first-token preferences against the opposite answer. Both requires both diagnostics.",
        "",
        "Kept counts teacher pairs with both complete answers generated correctly. The next three columns count kept pairs meeting each diagnostic. Gains and losses compare the edited file with the original refit at the same budget. Diagnostics always use the direct prompt, including when judging whether the effect survives longer generation.",
        "",
        "| Panel | Tokens | File | Teacher | Sensitive | Preferred | Both | Kept | Sensitive kept | Preferred kept | Both kept | Gains | Sensitive gains | Losses | Sensitive losses |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
