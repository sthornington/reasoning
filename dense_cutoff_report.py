"""Check signed predictions across matched cutoff changes and fresh replications."""

import dense_cutoff_fresh as fresh
from followups import row

trial, native = fresh.trial, fresh.native
original, rank = trial.data, trial.rank
m = native.earlier
START = "**Do the heads that write the cutoff predict the effect of an intervention?**"
LABELS = ("original", "new")
HEADER = "| Panel | Site | Set | Kind | Change | N | Correct | Cutoff | Both | Other gap | Cutoff gap | Gains | Losses | Stations up | Stations down |"


def decision(values, control, ids, arm):
    if arm not in ("positive", "negative"):
        raise ValueError("Expected signed site")
    b = values["unchanged"]
    z, d = values["zero"], values["double"]
    s = 1 if arm == "positive" else -1

    def total(v):
        return sum(v[i][0] for i in ids) * s

    def diff(v):
        a, bad = m.contrast(v, b, ids, 3)[2:]
        return (a - bad) * s

    return (
        total(z) > total(b) > total(d)
        and total(z) > total(control["zero"])
        and diff(z) > 0 > diff(d)
    )


def outputs(panel):
    if panel not in LABELS:
        raise ValueError("Unknown panel")
    new = panel == "new"
    inputs = fresh.checked() if new else original.checked()
    result = {}
    for arm in fresh.ARMS if new else rank.ARMS:
        if new:
            study, k = fresh.stage(arm)
        else:
            study, k = trial, arm
        if not study.marker(k).exists():
            continue
        values = study.checked(k)
        result[arm] = {name: m.outcomes(inputs, v) for name, v in values.items()}
    return inputs, result


def evaluate(inputs, result):
    decisions = {}
    for arm in ("head9", "positive", "negative"):
        ref = "head8" if arm == "head9" else "neutral"
        if arm not in result or ref not in result:
            continue
        scores = []
        for j in (0, 1):
            ids = m.group(inputs, j, "same")
            args = (result[arm], result[ref], ids)
            scores.append(
                native.decision(*args) if arm == "head9" else decision(*args, arm)
            )
        decisions[arm] = scores
    return decisions


def entries(panel, inputs, result, names):
    for arm, values in result.items():
        base = values["unchanged"]
        for j in (0, 1):
            for kind in m.KINDS:
                ids = m.group(inputs, j, kind)
                for rule, v in values.items():
                    yield row(
                        panel,
                        names[arm],
                        j + 1,
                        kind,
                        rule,
                        len(ids),
                        *m.describe(v, ids),
                        sum(v[i][0] and not base[i][0] for i in ids),
                        sum(base[i][0] and not v[i][0] for i in ids),
                        *m.contrast(v, base, ids, 3)[2:],
                    )


def report():
    if not rank.DONE.exists():
        return []
    sites = rank.checked()
    names = {k: f"{l}/{h}" for k, (l, h, _) in sites.items()}
    names.update(head9="18/9", head8="18/8")
    lines = [
        START
        + " [Rank all 832 Peak heads using only the two possible cutoff digits](ACTIVATIONS.md#which-attention-heads-write-the-cutoff-into-the-answer). Use the mean change on paired cutoffs at the first eight original stations. The units omit the final RMS denominator. The negative head has the inverse prediction. The control has the smallest absolute contrast in the layer of the positive head.",
        "",
        "| Prediction | Site | Mean contrast |",
        "|---|---|---:|",
    ]
    lines.extend(row(k, names[k], f"{v[-1]:.6f}") for k, v in sites.items())
    lines.append("")
    scores = []
    checks = []
    for panel in LABELS:
        if panel == "new" and not fresh.tap.marker(fresh.PEAK).exists():
            continue
        inputs, values = outputs(panel)
        scores.extend(entries(panel, inputs, values, names))
        for arm, (a, b) in evaluate(inputs, values).items():
            checks.append(
                row(panel, names[arm], *("yes" if x else "no" for x in (a, b, a and b)))
            )
    if checks:
        lines.extend(
            [
                "Each test requires both accuracy and station margin effects in the predicted directions and a stronger accuracy effect of silencing than its control. The original 18/9 results appear above. On [new stations](ACTIVATIONS.md#will-the-same-heads-behave-that-way-at-new-stations), set 1 preserves the question wording and set 2 changes it. Each set contains eight stations.",
                "",
                "| Panel | Site | Set 1 | Set 2 | Both |",
                "|---|---|---|---|---|",
                *checks,
                "",
            ]
        )
    if scores:
        lines.extend(
            [
                "The answers are supplied up to the final digit. Switch uses the paired cutoff query on same-side reports and the opposite month query on equal or conflicting reports. For layer 18 the query change always uses the other month. Gains and losses count correct tokens relative to the unmodified head. Both counts two correct tokens when the card month changes. Stations up and down count changes in the mean margin over the cutoff.",
                "",
                HEADER,
                "|---|---|---|---|---|" + "---:|" * 10,
                *scores,
                "",
            ]
        )
    return lines
