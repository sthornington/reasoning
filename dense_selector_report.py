"""Compare component readouts and independently generated evidence choices."""

import dense_selector_probe as probe
from followups import row

trial = probe.trial
START = "**Which parts of the comparison can we read out?**"


def diagnostic():
    if not probe.marker(probe.PILOT).is_file():
        return []
    pilot = probe.checked(probe.PILOT)
    out = [
        START
        + " On the earlier fitting exhibits, omit all variants of one exhibit at a time from the probe fit. Down is the input to the last down projection. Residual is the final state before normalization. Read the relevant side of the cutoff, direction of the question, verdict and unrelated side separately. Product combines the first two predicted signs. Each count is out of 192. Near and far differ by 0.1 and 1.0 from the cutoff. The unrelated offset is 0.2 throughout. The student itself previously trained on these exhibits.",
        "",
        "| File | Site | Distance | Relevant | Question | Verdict | Unrelated | Product |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *(
            row(k, site, "near" if step == 1 else "far", *values)
            for k in trial.FILES
            for site, step, *values in pilot[k]
        ),
        "",
    ]
    results, decisions = [], []
    for k in trial.FILES:
        if not probe.marker(k).is_file():
            continue
        data = probe.checked(k)
        for site in probe.SITES:
            components, tests = probe.summarize(data[site])
            results.append(row(k, site, *components))
            for rule, counts in zip(probe.RULES, tests, strict=True):
                decisions.append(row(k, site, rule, *counts))
    if results:
        out.extend(
            [
                "**Can the model identify a report by its date?** [Hold both distances at 0.1](ACTIVATIONS.md#can-a-model-switch-records-when-only-the-card-month-changes). Each diagnostic fits on 12 stations and evaluates on 12 others. Count correct signs out of 384. First and Second refer to the two measurements in order. Select predicts which report applies.",
                "",
                "| File | Site | First | Second | Select | Relevant | Question | Verdict |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
                *results,
                "",
                "Direct fits the verdict. Product combines predictions for the relevant value and question. Selector first picks a report from the predicted report signs using the predicted position. Each pair changes just the card month. Count two correct signs with different readings or equal readings. These diagnostic classifiers do not participate in answer generation.",
                "",
                "| File | Site | Probe | Verdict /384 | Conflict /96 | Equal /96 |",
                "|---|---|---|---:|---:|---:|",
                *decisions,
                "",
            ]
        )
    return out


def generated():
    test = trial.stage()
    costs, complete, matched = [], {}, []
    for name in (*test.ARMS, trial.TEACHER):
        if not test.marker(name).is_file():
            continue
        cfg, data, hit = test.experiment().checked(name)
        for order, d in data["trials"].items():
            if name == trial.TEACHER:
                complete["120B " + order] = hit[order]
                costs.append(
                    row(
                        "120B", order, "—", "—", "—", d["tokens"], f"{d['seconds']:.2f}"
                    )
                )
            else:
                complete[name] = hit[trial.t.FIRST]
                costs.append(
                    row(
                        name,
                        order,
                        cfg["parameters"],
                        cfg["bytes"],
                        f"{sum(data['buffers'].values()):.2f}",
                        d["tokens"],
                        f"{d['seconds']:.2f}",
                    )
                )
    if not complete:
        return []
    keys = (
        "valid",
        "correct",
        "values",
        "cited",
        "solved",
        "conflict",
        "agreement",
        "stable",
        "question",
        "groups",
    )
    for name, record in complete.items():
        if name not in test.ARMS:
            continue
        for model, gold in complete.items():
            if name == model or not (model.startswith(("120B ", "wide-"))):
                continue
            matched.append(
                row(
                    name,
                    model,
                    *(
                        v
                        for key in ("solved", "conflict", "stable")
                        for v in (len(gold[key]), len(gold[key] - record[key]))
                    ),
                )
            )
    out = [
        "**Complete independent submissions for the water depth test.** Each model receives both reports. The last 384 prompts count. A pair needs the correct verdict, station card and measurement on both prompts. Conflict and Equal switch the card month. Stable changes the unrelated reading alone. Question reverses the relation. Stations require all 32. Costs include the first twelve stations and show both generation orders on the students.",
        "",
        "| File | Valid | Verdict | Depth | Both citations | Correct | Conflict /96 | Equal /96 | Stable /192 | Question /192 | Stations /12 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *(row(name, *(len(v[key]) for key in keys)) for name, v in complete.items()),
        "",
        "| File | Order or budget | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]
    if matched:
        out.extend(
            [
                "| File | Reference | Correct | Missed | Conflict | Missed | Stable | Missed |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
                *matched,
                "",
            ]
        )
    return out


def openings():
    table = []
    masks = {}
    cases = trial.cases
    targets = probe.labels()[cases.HALF :]
    for k in trial.FILES:
        if not trial.capture().stage(k).marker(k).is_file():
            continue
        data, _ = trial.capture_record(k)
        winners = [r[4] for r in data["records"][cases.HALF : cases.N]]
        yes, no = data["tokens"][:2]
        right = {
            i
            for i, (w, label) in enumerate(
                zip(winners, targets, strict=True), cases.HALF
            )
            if w == (yes if label[-1] > 0 else no)
        }
        conflict = cases.pairs(right, 1, True)
        masks[k] = conflict
        missing = (
            len(masks[trial.cap.WIDE] - conflict) if trial.cap.WIDE in masks else "—"
        )
        table.append(
            row(
                k,
                winners.count(yes),
                winners.count(no),
                len(right),
                len(conflict),
                missing,
                len(cases.pairs(right, 1, False)),
            )
        )
    if not table:
        return []
    return [
        "**What would the model actually say first?** Read the winning token across the entire vocabulary on the evaluation stations, before any diagnostic classifier is applied. A conflicting pair requires two opposite correct opening tokens. Count Wide’s conflicting pairs missed by each file. Complete submissions also require citations.",
        "",
        "| File | YES | NO | Right /384 | Conflict /96 | Missed from Wide | Equal /96 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]


def report():
    return [*diagnostic(), *openings(), *generated()]
