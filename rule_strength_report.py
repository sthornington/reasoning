"""Ask when the signal inside the signed channels suffices for a complete pair."""

import rule_strength as m
import signed_transfer as outcomes
from followups import row

LABELS = {
    "Removed": "Removed",
    "Isolated": "Isolated",
    m.HALF: "Half",
    m.BASE: "Signed",
    m.DOUBLE: "Double",
}


def margin(x):
    if len(x) != 4:
        raise ValueError("Expected four name scores")
    return x[0] - max(x[1:])


def solved(scores):
    return outcomes.complete([margin(x) > 0 for x in scores])


def diagnostic(scores, k):
    values = scores[k]
    isolated = solved(scores["Isolated"])
    before = solved(scores[m.BASE])
    now = solved(values)
    opposite = outcomes.complete([x[0] > x[1] for x in values])
    return [
        len(opposite),
        len(now),
        len(now & isolated),
        len(now - before),
        len((now - before) & isolated),
        len(before - now),
        len((before - now) & isolated),
    ]


def slope(scores):
    # Compare each question to its strongest rival at the original gain.
    # Omit ties in the choice of strongest rival.
    n = pos = up = down = flat = 0
    for a, b, c, d in zip(
        *(scores[k] for k in (m.BASE, "Isolated", m.HALF, m.DOUBLE)), strict=True
    ):
        rival = max(a[1:])
        if a[1:].count(rival) != 1:
            continue
        i = a[1:].index(rival) + 1
        pred = b[0] - b[i]
        if pred == 0:
            continue
        n += 1
        pos += int(pred > 0)
        sign = (d[0] - d[i] - c[0] + c[i]) * pred
        up += int(sign > 0)
        down += int(sign < 0)
        flat += int(sign == 0)
    return [n, pos, up, down, flat]


def failures(qs, records, scores, teacher):
    hits = outcomes.answers(qs, records)
    by_id = {v["uid"]: v for v in records}
    preferred = outcomes.complete([x[0] > x[1] for x in scores])
    all_four = solved(scores)
    if len(qs) != len(scores) or not teacher <= set(range(len(qs) // 2)):
        raise ValueError("Wrong outcome panel")
    miss = (teacher & preferred) - hits
    neutral = set()
    for i, names in enumerate(m.identities(qs)):
        rec = by_id[qs[i].uid]
        if rec["done"] and rec["pred"].strip().casefold() in {
            m.r.NAMES[j].casefold() for j in names[2:]
        }:
            neutral.add(i // 2)
    return [
        len(teacher),
        len(teacher & preferred),
        len(teacher & all_four),
        len(teacher & hits),
        len(miss),
        len(neutral & miss),
        len(miss - all_four),
    ]


def report():
    if not m.DONE.exists():
        return []
    import rule_contrast
    import rule_structure_report as stats

    _, data = m.verified()
    scans, slopes, matched, full = [], [], [], []
    for label, bench in m.PANELS.items():
        table = data["scores"][label]
        slopes.append(row(label, *slope(table)))
        for k, name in LABELS.items():
            scans.append(row(label, name, *diagnostic(table, k)))
        qs = bench.questions()
        subset = m.edit.swaps.cases(bench)
        teacher = None
        if bench.marker("teacher", 768).exists():
            source = bench.checked("teacher", 768)[0]["rows"]
            teacher = outcomes.answers(qs, source)
            sample = outcomes.answers(subset, source)
        for budget in (24, 768):
            if not bench.marker(m.BASE, budget).exists():
                continue
            ref = bench.checked(m.BASE, budget)[0]["rows"]
            base = outcomes.answers(qs, ref)
            for k in (m.BASE, *m.FACTORS):
                if not bench.marker(k, budget).exists():
                    continue
                rows = ref if k == m.BASE else bench.checked(k, budget)[0]["rows"]
                pairs = outcomes.answers(qs, rows)
                refset = set(range(72)) if teacher is None else teacher
                wins = pairs & refset
                old = base & refset
                diff = [
                    sum((i in wins) - (i in old) for i in range(j, j + 6))
                    for j in range(0, 72, 6)
                ]
                if len(qs) != 144 or any(
                    int(q.uid.split("-")[1]) != i // 12 for i, q in enumerate(qs)
                ):
                    raise ValueError("Changed family order")
                full.append(
                    row(
                        label,
                        budget,
                        LABELS[k],
                        len(pairs),
                        len(refset) if teacher is not None else "Pending",
                        len(wins) if teacher is not None else "–",
                        len(wins - old),
                        len(old - wins),
                        stats.interval(diff),
                    )
                )
                if budget == 24 and teacher is not None:
                    matched.append(
                        row(label, LABELS[k], *failures(subset, rows, table[k], sample))
                    )
    lines = [
        "### Do the 24 channels favor the winner over all three rivals?",
        "",
        "The [strength test](ACTIVATIONS.md#does-the-signed-pathway-favor-a-different-person) varies only the 24 up projection rows in the signed gate file. Half and Double changed exactly the predicted weights after decoding. Their four first-token scores agreed exactly with changing the activations at the final prompt position. Removed zeros this contribution at that position only. Isolated scores only the contribution of these channels before the common normalization divisor. Both are diagnostics.",
        "",
        "Each count requires both questions in a pair, with 48 pairs per panel. Two compares the winner to its opposite. Four adds the other two names. Inside counts pairs also correct in the isolated channels. Changes are relative to Signed.",
        "",
        "| Panel | Signal | Two | Four | Four and inside | Gain | Gain inside | Loss | Loss inside |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *scans,
        "",
        "For each of 96 prompts, hold fixed the strongest rival in the signed file. Predict the direction of change in the margin from Half to Double using just the 24 channels. Exclude ties between rivals and zero predictions. Positive predicts an increase.",
        "",
        "| Panel | Scored | Positive | Agreed | Reversed | Unchanged |",
        "|---|---:|---:|---:|---:|---:|",
        *slopes,
        "",
    ]
    if matched:
        lines.extend(
            [
                "Restrict the same 48 pairs to those solved by the 120B teacher at 768 tokens. Free counts both correct short answers at 24 tokens. Miss counts pairs with two correct preferences against the opposite but at least one failed reply. Neutral counts those misses where a reply named someone satisfying two statements. Four failed counts misses already lost against all three rivals.",
                "",
                "| Panel | Signal | Teacher | Two | Four | Free | Miss | Neutral | Four failed |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *matched,
                "",
            ]
        )
    if full:
        lines.extend(
            [
                "The 72 pairs per panel below include all three wordings. Gains and losses are relative to Signed at the same budget on the pairs the teacher solved with 768 tokens. While a teacher run is pending they use all pairs. Intervals resample whole puzzle families and describe net change.",
                "",
                "| Panel | Budget | Signal | Pairs | Teacher | Kept | Gain | Loss | 95% interval |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|",
                *full,
                "",
            ]
        )
    lines.extend(rule_contrast.report(data))
    return lines
