"""Report independent decisions separately from the opening work exchange."""

from collections import Counter
from statistics import mean

import rule_station_time as t
from followups import row


def probes(arm, cases, book, records):
    from rule_station_report import comparison

    subset = [q for q in cases if q["condition"] in t.OTHER]
    groups = [
        {q["uid"] for q in subset if q["name"] in book.TOPICS[i : i + 2]}
        for i in range(0, 12, 2)
    ]
    results = []
    own = {r[0] for r in records if r[2] == "current"}
    for j, name in enumerate(("Own", "Registry", "Direction"), start=2):
        current = {r[0] for r in records if r[j] == "current"}
        alternate = sum(r[j] == "alternate" for r in records)
        results.append(
            row(
                arm,
                name,
                f"{mean(r[1] for r in records):.1f}",
                len(current),
                alternate,
                *comparison(groups, own, current),
            )
        )
    return results


def report(budgets, cases, book):
    from rule_station_report import OUTCOMES, failures

    decisions, costs, swaps, errors = [], [], [], []
    for arm in t.ARMS:
        for cap in t.CAPS:
            if not t.marker(arm, cap).exists():
                continue
            guided, _ = t.cue.checked(arm, t.cue.ADDED)
            full = budgets[t.MODE]
            scores, data = t.checked(arm, cap)
            for skill in (
                "Opening",
                "Searches",
                "Search pairs",
                "Reading",
                "Reading pairs",
                "Correct allowing extra",
            ):
                n, hits = scores[skill]
                teacher = full[t.s.TEACHER][skill][1]
                short = guided[skill][1]
                long = full[arm][skill][1]
                decisions.append(
                    row(
                        arm,
                        cap,
                        skill,
                        n,
                        len(short),
                        len(long),
                        len(hits),
                        len(hits - short),
                        len(short - hits),
                        len(hits - long),
                        len(long - hits),
                        len(teacher & hits),
                        len(teacher - hits),
                    )
                )
            for skill, hist in failures(cases, book, scores, data["rows"]).items():
                errors.append(row(arm, cap, skill, *(hist[k] for k in OUTCOMES)))
            states = Counter(data["states"])
            actions = [a for r in data["rows"] for a in r["actions"]]
            costs.append(
                row(
                    arm,
                    cap,
                    len(actions),
                    *(states[k] for k in t.STATES),
                    sum(a[2] for a in actions),
                    f"{data['seconds']:.2f}",
                    f"{sum(data['buffers'].values()):,.2f}",
                    f"{data['probe_seconds']:.2f}",
                )
            )
            if data["probe"]:
                swaps.extend(probes(arm, cases, book, data["probe"]))
    if not decisions:
        return []
    return [
        "### Does reserving time for an action restore search?",
        "",
        "All three settings give the student the same guidance. Guided closes the work field immediately. Open allows 768 tokens. [Reserve](ACTIVATIONS.md#can-a-student-use-its-own-work-to-choose-the-missing-source) allows up to the stated work limit before closing a still open field and allowing 24 action tokens. Including the three inserted tokens, maximum costs are 91 and 768 per decision. Gains and losses compare Reserve with each reference on identical cases. Kept and missed count the deliberating teacher’s successes. Its budget is larger than the short reserve.",
        "",
        "| File | Work | Task | Cases | Guided | Open | Reserve | Gain vs guided | Loss vs guided | Gain vs open | Loss vs open | Kept | Missed |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *decisions,
        "",
        "First errors use the same categories as the unmodified station runs.",
        "",
        "| File | Work | Task | Solved | Early | Tool | Key | Extra | Cutoff | Invalid | Citation | Verdict | Both |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *errors,
        "",
        "Closed counts voluntary work boundaries. Limit and Stop count forced boundaries after using the work allowance or ending early. Charged tokens include inserted boundaries and stop tokens. Independent inference excludes the probe and MCP response time. MiB sums the reported server buffers.",
        "",
        "| File | Work | Actions | Closed | Limit | Stop | Charged tokens | Seconds | MiB | Probe seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
        "The diagnostic uses 96 openings per file. Only the work excerpt changes. Registry exchanges it with a case needing the other source. Direction exchanges it with a case needing the same source. Current and alternate count exact first calls including the key. Gains and losses compare current calls with Own. Better, worse and tied count the six station groups. No probe contributes to independent scores.",
        "",
        "| File | Work from | Mean tokens | Current | Alternate | Gained | Lost | Better | Worse | Tied |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *swaps,
        "",
    ]
