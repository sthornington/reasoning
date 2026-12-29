"""Count related variants once when exchanging the labels of two models."""

from collections import Counter


def families(bench):
    import rule_fifth

    qs = bench.questions()
    if len(qs) != 144:
        raise ValueError("Wrong panel length")
    name_sets = [frozenset(rule_fifth.s.f.names.roles(q.prompt)) for q in qs]
    groups = {}
    for j in range(0, len(qs), 2):
        a, b = name_sets[j : j + 2]
        if a != b or len(a) != 4:
            raise ValueError("Unmatched prompts")
        groups.setdefault(a, set()).add(j // 2)
    if len(groups) != 12 or any(len(v) != 6 for v in groups.values()):
        raise ValueError("Expected twelve families with six pairs each")
    return tuple(groups.values())


def grouped(groups, base, now):
    population = set().union(*groups)
    if (
        not groups
        or len(population) != sum(map(len, groups))
        or not (base | now) <= population
    ):
        raise ValueError("Unmatched families")
    net = [len(group & now) - len(group & base) for group in groups]
    ways = Counter({0: 1})
    for d in net:
        following = Counter()
        for a, n in ways.items():
            following[a + d] += n
            following[a - d] += n
        ways = following
    total = abs(sum(net))
    extreme = sum(v for k, v in ways.items() if abs(k) >= total)
    return [
        len(now - base),
        len(base - now),
        sum(i > 0 for i in net),
        sum(i < 0 for i in net),
        net.count(0),
        extreme / 2 ** len(groups),
    ]


def table(bench, teacher, static):
    from followups import row

    groups = families(bench)
    base = static["project"]
    rows = []
    for k, hits in static.items():
        if k == "project":
            continue
        for subset, mask in (("All", set(range(72))), ("Teacher", teacher)):
            gains, losses, better, worse, same, p = grouped(
                groups, base & mask, hits & mask
            )
            rows.append(row(k, subset, gains, losses, better, worse, same, f"{p:.4f}"))
    return [
        "Each group contains six related pairs using the same four people. Better, Worse and Tied compare the total number solved per group against Project. The two-sided permutation p-value counts how often exchanging the two model labels within whole groups yields an absolute net change at least as large. It assumes exchangeability within each group under the null and enumerates all 4,096 assignments. Comparisons are exploratory with no adjustment for multiple tests. Teacher restricts the analysis to pairs the 120B model solved.",
        "",
        "| File | Subset | Pairs gained | Pairs lost | Better | Worse | Tied | Grouped p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
