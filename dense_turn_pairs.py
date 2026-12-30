"""Compare fixed files on whole question groups, including every lost teacher success."""

import random
from functools import lru_cache

import dense_start_report as r
import dense_turn as m
from followups import row

d, g = r.d, r.g
TITLE = "### How reliable is the change across rule groups?"
DRAWS = 2000
SEED = 470293
KEYS = ("answers", "count", "equivalent", "groups")


def cases(panel, answers):
    parts = r.measure(d.RULES, panel, answers)
    return {"answers": parts["one"] | parts["three"], **parts}


@lru_cache(maxsize=1)
def samples(domains):
    if (
        len(domains) != 56
        or len(set(domains)) != 2
        or any(domains.count(x) != 28 for x in domains)
    ):
        raise ValueError("Expected two panels of 28 groups")
    strata = [
        [i for i, x in enumerate(domains) if x == v] for v in sorted(set(domains))
    ]
    gen = random.Random(SEED)
    return tuple(
        tuple(gen.choice(items) for items in strata for _ in items)
        for _ in range(DRAWS)
    )


def difference(before, after, eligible, draws):
    if any(type(x) is not int or not 0 <= x < 224 for x in before | after | eligible):
        raise ValueError("Unmatched group")
    base = before & eligible
    edited = after & eligible
    net = [0] * 56
    totals = [0] * 56
    for i in eligible:
        totals[i // 4] += 1
        net[i // 4] += int(i in edited) - int(i in base)
    values = []
    for ids in draws:
        n = sum(totals[i] for i in ids)
        if n:
            values.append(100 * sum(net[i] for i in ids) / n)
    result = [
        len(eligible),
        len(base),
        len(edited),
        len(edited - base),
        len(base - edited),
    ]
    if not values:
        return [*result, "–", "–"]
    values.sort()
    interval = [values[int(a * (len(values) - 1))] for a in (0.025, 0.975)]
    return [
        *result,
        f"{100 * sum(net) / len(eligible):+.1f}",
        f"{interval[0]:+.1f} to {interval[1]:+.1f}",
    ]


def report():
    if not d.marker(d.RULES, m.NEW, m).exists():
        return []
    panel = g.study()
    domains = tuple(q.domain for q in panel[0][::4])
    draws = samples(domains)
    gold = cases(panel, g.teacher(panel))

    def current(arm):
        return d.checked(d.RULES, arm, panel, m)

    def original(arm):
        return d.ref.checked(arm, panel)

    runs = {k: original(k) for k in (d.z.SELF, d.z.START)}
    runs[m.NEW] = current(m.NEW)
    for arm in (m.OLD, m.DROP):
        if d.marker(d.RULES, arm, m).exists():
            runs[arm] = current(arm)
    for arm in (d.w.m.OTHER, d.w.m.FULL):
        if d.rules.marker(arm).exists():
            runs[arm] = d.rules.checked(arm, panel)
    scores, cost = [], []
    target = cases(panel, runs[m.NEW][1])
    for name, (_, answers, records) in runs.items():
        test = cases(panel, answers)
        first, other = d.p.ORDERS
        doc = records[first]
        calls = [v for _, seq in doc["calls"] for v in seq]
        hits = test["answers"]
        if len(calls) != 224:
            raise ValueError("Incomplete run")
        cost.append(
            row(
                name,
                len(hits),
                len(hits & gold["answers"]),
                sum(state == "limit" for _, state in calls),
                sum(map(bool, records[other]["divergence"])),
                *r.parallel.cost(doc),
            )
        )
        if name == m.NEW:
            continue
        scores.append(
            row(
                name,
                "all answers",
                *difference(test["answers"], target["answers"], set(range(224)), draws),
            )
        )
        for key in KEYS:
            scores.append(
                row(name, key, *difference(test[key], target[key], gold[key], draws))
            )
    return [
        TITLE,
        "",
        "These retrospective comparisons use the same 224 questions. The top table gives all correct answers, correct answers shared with the ordinary teacher, compulsory closures, path changes on shuffling, and first-order costs. Common and alternate are controller overrides on Self. The other rows use the unchanged decoder. Every student has the same 3,245,718,528 parameters and weight bytes.",
        "",
        "| File | Correct | Shared | At work cap | Path changes | Buffers MiB | Seconds | Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *cost,
        "",
        "The rotated file is compared with each baseline. All answers includes every prompt. Other rows include only teacher successes. Gains and losses count the specific successes that differ between the two files. Net and the 95% interval are percentage points. We resampled whole four-question groups 2,000 times, keeping 28 groups from each structural class per draw. This describes variability across the observed structures. It cannot correct for earlier exploration, repeated names or selection of this task family.",
        "",
        "| Baseline | Set | Cases | Before | Rotated | Gained | Lost | Net | 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *scores,
        "",
    ]
