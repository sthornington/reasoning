"""Exact stratified resampling of the matched changes on transfer problems."""

from collections import Counter

import dense_scale_entry_trial as trial
import dense_scale_offset_report as offset
import dense_scale_start as timing
import dense_scale_transfer_report as r
from dense_channel_report import table
from followups import row

d, t, c = trial.d, trial.t, trial.c
START = "**How sensitive are these changes to the choice of underlying problems?**"


def distribution(families):
    if not families or any(not v for v in families):
        raise ValueError("No groups")
    ways = Counter({0: 1})
    total = 1
    for counts in families:
        options = Counter(counts)
        for _ in counts:
            after = Counter()
            for x, n in ways.items():
                for y, k in options.items():
                    after[x + y] += n * k
            ways = after
            total *= len(counts)
    if sum(ways.values()) != total or sum(
        x * n for x, n in ways.items()
    ) != total * sum(map(sum, families)):
        raise ValueError("Inconsistent distribution")
    return ways


def describe(families):
    freq = distribution(families)
    n = sum(freq.values())

    def quantile(p):
        s = 0
        for x, k in sorted(freq.items()):
            s += k
            if 40 * s >= p * n:
                return x
        raise ValueError("Missing quantile")

    vals = [v for group in families for v in group]
    return [
        len(vals),
        sum(x > 0 for x in vals),
        vals.count(0),
        sum(x < 0 for x in vals),
        sum(vals),
        quantile(1),
        quantile(39),
    ]


def change(groups, before, after, teacher):
    gains = Counter(q[0] for q in (after - before) & teacher)
    losses = Counter(q[0] for q in (before - after) & teacher)
    ids = [v for part in groups for v in part]
    if len(ids) != len(set(ids)) or not (gains.keys() | losses.keys()) <= set(ids):
        raise ValueError("Mismatched problems")
    return [[gains[k] - losses[k] for k in family] for family in groups]


def report():
    v = trial.sealed()
    if not v.marker(c.RESET, t.LONG).is_file():
        return []
    v.checked(c.RESET, t.LONG)
    qs = t.panel().study()[t.s.TEST]
    teacher = t.teacher().checked(t.s.TEST)["rows"]
    groups = [sorted({q.group for q in qs if q.kind == kind}) for kind in t.KINDS]
    if list(map(len, groups)) != [8] * 4 or set(
        Counter(q.group for q in qs).values()
    ) != {12}:
        raise ValueError("Expected 32 groups of twelve")

    def score(rows):
        return r.score(qs, rows, t.KINDS)[1]

    gold = score(teacher)
    data = {m: score(v.checked(m, t.LONG)["rows"]) for m in (c.BASE, *d.ARMS)}
    compare = [(m, c.BASE, m) for m in d.ARMS]
    if timing.marker(timing.BACK).is_file():
        timing.checked(timing.BACK)
        for m in (timing.ONE, timing.LONG):
            data[m] = score(timing.checked(m)["rows"])
            compare.append((m, c.BASE, m))
    tests = [("reserve", data, compare)]
    panel = offset.panel(offset.TAG)
    if panel:
        if qs != panel[0]:
            raise ValueError("Different transfer problems")
        gates = {key: score(doc["rows"]) for key, doc in panel[1].items()}
        pairs = [
            (m, "padded" if m.startswith("wide-") else "fit", m) for m in offset.d.PAIRS
        ]
        tests.append(("direct", gates, pairs))
    items = []
    for budget, values, pairs in tests:
        for name, base, k in pairs:
            for unit in ("answer", "reversal"):
                delta = change(groups, values[base][unit], values[k][unit], gold[unit])
                for subset, parts in (("all", delta), ("changed", delta[1:])):
                    items.append(row(budget, name, unit, subset, *describe(parts)))
    return [
        START
        + " [Resampling](ACTIVATIONS.md#how-much-do-a-few-underlying-problems-affect-these-changes). Each edit is compared with the unmodified model at the same width and allowance. Up, Tie and Down count groups by net change on teacher successes. Net counts answers or reversals gained minus lost. Low and High are the central 95% limits from resampling entire groups within families. Changed excludes parcels. These are descriptive ranges after looking at the results.",
        "",
        *table("Mode/File/Unit/Tasks/Groups/Up/Tie/Down/Net/Low/High", items, 4),
    ]
