"""Summarize complete context reversals and name substitutions."""

from statistics import mean

import dense_context_trial as t
from followups import row

x, g = t.x, t.g
START = "**Does an earlier clue reverse the effect of a later one?**"


def logic(cases, rows):
    if len(cases) != x.LOGIC or len(rows) != len(cases):
        raise ValueError("Incomplete logic")
    positive = both = restricted = full = right = maximal = native = 0
    for i in range(0, len(rows), 8):
        gaps = []
        local = exact = 0
        for (q, (a, b, counts)), r in zip(
            cases[i : i + 8], rows[i : i + 8], strict=True
        ):
            gaps.append(r[a] - r[b])
            top = max(range(4), key=lambda j: r[j])
            chosen = x.LETTERS[top]
            valid = r[:4].count(r[top]) == 1
            local += valid and chosen == q["gold"]
            maximal += valid and counts[top] == max(counts)
            native += t.winner(r) in x.CODES
            exact += t.winner(r) == x.CODES[x.LETTERS.index(q["gold"])]
        effects = [
            gaps[0] - gaps[1],
            gaps[2] - gaps[3],
            gaps[5] - gaps[4],
            gaps[7] - gaps[6],
        ]
        positive += sum(v > 0 for v in effects)
        both += min(effects) > 0
        restricted += local == 8
        full += exact == 8
        right += local
    return [positive, both, maximal, right, restricted, native, full]


def cards(cases, rows, obs):
    if len(cases) != x.CARDS or len(rows) != len(cases):
        raise ValueError("Incomplete cards")
    effects = []
    correct = miss = complete = strong = agree = 0
    for i in range(0, x.CARDS, 3):
        if cases[i][1][1] != obs:
            continue
        block = rows[i : i + 3]
        wanted = [g.tab.ACTIONS[q["gold"]] for q, _ in cases[i : i + 3]]
        wins = [t.winner(z) for z in block]
        margin = [z[6] - z[7] for z in block]
        shift = mean(margin[1:]) - margin[0]
        control = abs(margin[1] - margin[2])
        effects.append((shift, control))
        correct += wins[0] == wanted[0]
        miss += sum(w == v for w, v in zip(wins[1:], wanted[1:], strict=True))
        complete += wins == wanted
        strong += shift > control
        agree += wins[1] == wins[2]
    if len(effects) != 96:
        raise ValueError("Unbalanced observations")
    return [
        correct,
        miss,
        complete,
        agree,
        strong,
        *(f"{mean(v):.3f}" for v in zip(*effects, strict=True)),
    ]


def breakdown(rows, obs):
    from collections import Counter

    counts = Counter(
        t.winner(r)
        for r, (q, (_, seen)) in zip(rows, x.cards(), strict=True)
        if seen == obs and q["gold"] == "WEB"
    )
    values = [counts[g.tab.ACTIONS[k]] for k in ("WEB", "FACT", "YES", "NO")]
    if sum(counts.values()) != 96:
        raise ValueError("Unbalanced card positions")
    return [*values, 96 - sum(values)]


def differences(cases, baseline, modified):
    targets = dict(zip(x.LETTERS, x.CODES, strict=True)) | g.tab.ACTIONS
    truth = [targets[q["gold"]] for q, _ in cases]

    def correct(rows):
        if len(rows) != x.LOGIC + x.CARDS or len(rows) != len(truth):
            raise ValueError("Unmatched cases")
        valid = {i for i, v in enumerate(rows) if t.winner(v) == truth[i]}
        return (
            valid.intersection(range(x.LOGIC)),
            valid.difference(range(x.LOGIC)),
            {i for i in range(x.LOGIC, len(rows), 3) if {i, i + 1, i + 2} <= valid},
        )

    return [
        v
        for old, new in zip(correct(baseline), correct(modified), strict=True)
        for v in (len(old & new), len(new - old), len(old - new))
    ]


def report():
    if not t.marker(t.PARENT).exists():
        return []
    cases = x.cases()
    checks = []
    first = []
    second = []
    choices = []
    differences_table = []
    for a in t.ORDER:
        if not t.marker(a).is_file():
            continue
        data = t.checked(a)["rows"]
        if a == t.DRIFT:
            baseline = data[:-256]
        if a in g.ARMS:
            differences_table.append(row(a, *differences(cases, baseline, data[:-256])))
        first.append(row(a, *logic(cases[: x.LOGIC], data[: x.LOGIC])))
        for obs in (False, True):
            choices.append(
                row(
                    a,
                    "unrelated" if obs else "absent",
                    *breakdown(data[x.LOGIC : -256], obs),
                )
            )
            second.append(
                row(
                    a,
                    "unrelated" if obs else "absent",
                    *cards(cases[x.LOGIC :], data[x.LOGIC : -256], obs),
                )
            )
        if a in (*g.ARMS, t.DRIFT, t.RESET):
            past = g.checked(t.DRIFT)
            mode = a if a in g.ARMS else g.BASE
            observed = list(map(t.winner, data[-256:]))
            original = past["winners"]["native"]
            pred = past["winners"][mode]
            actual = g.scores({g.BASE: original, "run": observed}, g.tab.labels()[1])[
                "run"
            ]
            checks.append(
                row(
                    a, sum(u != v for u, v in zip(pred, observed, strict=True)), *actual
                )
            )
    rollback = (
        "Reload matched every score and recorded activation."
        if t.marker(t.RESET).exists()
        else "Reload check pending."
    )
    return [
        START
        + " [One true statement](ACTIVATIONS.md#can-an-earlier-clue-reverse-the-effect-of-a-later-one). All 24 letter assignments in two orders. Right sign counts pairs where the change in the correct direction wins on the two competing letters. Both signs requires all four changes in one group to go in the right direction. Max counts how often the preferred letter satisfied the most statements. Right restricts choice to the four letters. Native counts a letter winning over the whole vocabulary. A complete group requires all eight choices correct. The layouts reuse one structure.",
        "",
        "| File | Right sign /192 | Both signs /48 | Max /384 | Right /384 | Groups /48 | Native /384 | Native groups /48 |",
        "|---|" + "---:|" * 7,
        *first,
        "",
        "**Does changing one name switch the tool?** [Single-token card controls](ACTIVATIONS.md#can-one-matching-name-change-a-lookup). Each triple changes only one name. Visible needs the web. Missing needs the catalog on two unrelated names. Same counts an unchanged first token between these unrelated names. Shift measures the mean change in FACT minus WEB preference from visible to missing. Control measures the absolute change between unrelated names. Larger counts Shift above Control on a triple. All scores use native deployments. These are first tokens only.",
        "",
        "| File | Observation | Visible /96 | Missing /192 | Triples /96 | Same /96 | Larger /96 | Shift | Control |",
        "|---|---|" + "---:|" * 7,
        *second,
        "",
        "First token when the requested card is already on display. All 96 cases per condition need a web lookup.",
        "",
        "| File | Observation | WEB | FACT | YES | NO | Other |",
        "|---|---|" + "---:|" * 5,
        *choices,
        "",
        *(
            [
                "Changes from native Drift on the controlled test. Kept, gained and lost count exact first-token answers on 384 logic questions and 576 card displays, then all three actions on 192 groups of displays.",
                "",
                "| Edit | Logic kept | Gained | Lost | Cards kept | Gained | Lost | Triples kept | Gained | Lost |",
                "|---|" + "---:|" * 9,
                *differences_table,
            ]
            if differences_table
            else []
        ),
        "",
        "On 256 original development histories, compare native winners with the prediction from the saved gain. All changes and losses use the unedited native drift file as reference. "
        + rollback,
        "",
        *(
            [
                "| File | Forecast misses /256 | Reasoning changes /192 | Tool changes /64 | Right /64 | Lost | Gained | Groups /8 | Both /16 |",
                "|---|" + "---:|" * 8,
                *checks,
                "",
            ]
            if checks
            else []
        ),
    ]
