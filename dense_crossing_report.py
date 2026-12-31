"""Cross report order, question direction and month on the same physical readings."""

from decimal import Decimal
from itertools import product

import dense_polar_trial as donor
import dense_ready_trial as ready
import dense_station_report as station
from followups import row

START = "**Can the comparison handle both orders and both directions?**"
t, cases = ready.t, ready.stations.cases


def groups():
    result = {}
    for i, q in enumerate(cases.cases()):
        if i < cases.HALF or q["left"] == q["right"]:
            continue
        _, _, first, second, _ = q["user"].splitlines()
        key = (q["identity"], *sorted((first, second)))
        variant = (q["order"], q["choice"], q["above"])
        if variant in result.setdefault(key, {}):
            raise ValueError("Repeated crossing")
        result[key][variant] = i
    expected = set(product((0, 1), (0, 1), (False, True)))
    if len(result) != 24 or any(set(v) != expected for v in result.values()):
        raise ValueError("Incomplete station crossing")
    return {min(v.values()): set(v.values()) for v in result.values()}


def passed(windows, hits):
    return {i for i, group in windows.items() if group <= hits}


def failures(rows, budget, hit):
    counts = [0] * 6
    prompts = list(cases.cases())
    if len(rows) != len(prompts):
        raise ValueError("Truncated submission panel")
    for q, answer in zip(prompts[cases.HALF :], rows[cases.HALF :], strict=True):
        word, _, right = cases.training.source.score(q, answer, budget)
        if right:
            continue
        if not word:
            index = 0
        elif word != q["gold"]:
            index = 1
        else:
            _, card, measurement = answer[0].split()
            value = Decimal(measurement) * 10
            if card != q["card"]:
                index = 2
            elif value == q["value"] - q["step"]:
                index = 3
            elif q["left"] != q["right"] and value == q["value"] - 2 * q["step"]:
                index = 4
            else:
                index = 5
        counts[index] += 1
    if sum(counts) + len(hit["solved"]) != cases.HALF or sum(counts[2:]) != len(
        hit["correct"] - hit["solved"]
    ):
        raise ValueError("Unmatched error accounting")
    return counts


def report():
    windows = groups()
    errors = []
    rows, changes, seen = [], [], {}
    source = ready.stations.stage()
    if not source.marker(ready.reference.NAME).is_file():
        return []

    def include(name, hit, rows0, budget=24):
        errors.append(row(name, *failures(rows0, budget, hit), len(hit["solved"])))
        full = passed(windows, hit["solved"])
        seen[name] = {**hit, "eight": full}
        rows.append(
            row(
                name,
                len(hit["solved"]),
                len(hit["conflict"]),
                len(passed(windows, hit["correct"])),
                len(full),
            )
        )

    for name in (*source.ARMS, ready.check.TEACHER):
        if source.marker(name).is_file():
            _, doc, results = source.experiment().checked(name)
            if name == ready.check.TEACHER:
                for budget, hit in results.items():
                    include(
                        "120B " + budget,
                        hit,
                        doc["trials"][budget]["rows"],
                        int(budget),
                    )
            else:
                include(name, results[t.FIRST], doc["trials"][t.FIRST]["rows"])

    for title, study in (
        ("Verified", ready),
        ("Wide", donor.driver(donor.training.SMALL)),
        ("120B", donor.driver(donor.training.LARGE)),
    ):
        evaluation = study.paired(True)
        for k in study.fit.FILES:
            matched = {}
            for arm in study.fit.ARMS:
                name = k + "-" + arm
                if not evaluation.marker(name).is_file():
                    continue
                cfg, doc, data = evaluation.experiment().checked(name)
                tag = title + " / " + name
                include(tag, data[t.FIRST], doc["trials"][t.FIRST]["rows"])
                matched[arm] = cfg, seen[tag]
            if not {study.fit.DIRECT, study.fit.PRODUCT} <= matched.keys():
                continue
            a, baseline = matched[study.fit.DIRECT]
            b, current = matched[study.fit.PRODUCT]
            if (
                any(a[q] != b[q] for q in ("model", "bytes", "parameters"))
                or a["adapter"] == b["adapter"]
            ):
                raise ValueError("Different base or identical adapters")
            for key in ("solved", "conflict", "eight", "cited"):
                before, after = baseline[key], current[key]
                changes.append(
                    row(
                        title,
                        k,
                        key,
                        len(before),
                        len(after),
                        len(after - before),
                        len(before - after),
                        *station.by_station(before, after),
                    )
                )
    out = [
        START
        + " [Keep the two dated readings fixed](ACTIVATIONS.md#does-the-comparison-survive-reversing-both-the-question-and-report-order). For each contradictory set require all eight combinations of question, card month and report order. Verdict sets require valid submissions with the correct opening decisions. Complete sets also require both citations. The label before each slash identifies the source of the fitting signs. The 120B rows with a token budget are the original teacher.",
        "",
        "| File | Correct /384 | Conflict /96 | Verdict sets /24 | Complete sets /24 |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    out.extend(
        [
            "Assign each of the 384 responses to one column, from left to right. Count a citation error only after a valid, correct verdict. Threshold means the answer reported the cutoff from the question. Other report means the measurement belonged to the unselected month and differed from the requested reading. Matching a number cannot establish why it was chosen.",
            "",
            "| File | Invalid | Wrong verdict | Wrong card | Threshold | Other report | Other reading | Correct |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            *errors,
            "",
        ]
    )
    if changes:
        out.extend(
            [
                "**Does combining the two signs outperform the direct verdict?** Compare the two readouts with the same readiness training and the same physical base. Gained and Lost compare the exact items. Better, Tied and Worse count stations. Eight counts complete sets with the same dated readings.",
                "",
                "| Training | Layout | Measure | Direct | Product | Gained | Lost | Better | Tied | Worse |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *changes,
                "",
            ]
        )
    return out
