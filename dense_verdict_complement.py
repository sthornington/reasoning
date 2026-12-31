"""Matched operator rewrites from recorded, independently validated answers."""

import dense_boundary_trial as baseline
import dense_deliberation_teacher as teacher
from followups import row

WORDS = ("less than", "at least")


def analyze(items, replies, limit):
    """Reuse each recorded response for its logical complement with the same citation."""
    pairs = {}
    for q, reply in zip(items, replies, strict=True):
        direction = int(q["above"] if "above" in q else q["key"][4])
        word = WORDS[direction]
        if q["user"].count(word) != 1 or WORDS[1 - direction] in q["user"]:
            raise ValueError("Unexpected comparison")
        key = (q["system"], q["user"].replace(word, "{op}"), q["card"], q["value"])
        pair = pairs.setdefault(key, {})
        if direction in pair:
            raise ValueError("Repeated direction")
        pair[direction] = q["gold"], baseline.cases.score(q, reply, limit)
    if not pairs or any(
        set(pair) != {0, 1} or {gold for gold, _ in pair.values()} != {"YES", "NO"}
        for pair in pairs.values()
    ):
        raise ValueError("Different prompts or answers are not logical complements")
    stats = []
    invert = {"YES": "NO", "NO": "YES", None: None}
    for target in (0, 1):
        no = yes = own = added = lost = both = 0
        for pair in pairs.values():
            gold, (verdict, _, correct) = pair[target]
            _, (other, cited, _) = pair[1 - target]
            replaced = cited and invert[other] == gold
            no += verdict == "NO"
            yes += verdict == "YES"
            own += correct
            added += replaced and not correct
            lost += correct and not replaced
            both += replaced and correct
        stats.append(
            [
                WORDS[target],
                len(pairs),
                yes,
                no,
                own,
                both,
                added,
                lost,
                own + added - lost,
            ]
        )
    return stats


def report():
    rows = []

    def add(name, file, role, qs, replies, cap):
        for values in analyze(qs, replies, cap):
            rows.append(row(name, file, role, *values))

    original = list(baseline.cases.cases())
    for arm in (baseline.TEACHER, baseline.u.D, baseline.u.UNION):
        if not baseline.marker(arm).exists():
            continue
        is_teacher = arm == baseline.TEACHER
        runs = baseline.checked(arm)[1]["trials"]
        for order in ("24", "768") if is_teacher else ("first",):
            cap = int(order) if is_teacher else 24
            add(
                "original",
                "120B" if is_teacher else arm,
                cap,
                original,
                runs[order]["rows"],
                cap,
            )
    for panel in teacher.SETS:
        for cap in teacher.LIMITS:
            if teacher.marker(panel, cap).exists():
                data, _ = teacher.checked(panel, cap)
                add(panel, "120B", cap, teacher.questions(panel), data["rows"], cap)
    if not rows:
        return []
    return [
        "**Reversing the question.** The [operator check](ACTIVATIONS.md#does-one-wording-carry-a-comparison-that-the-other-loses) reuses replies on the same evidence. YES and NO count parsed verdicts on the original wording. Correct includes the citation. For the rewrite, take the other wording's answer, invert its verdict and keep its citation. Kept, gained and lost compare with the original on the indicated wording. The rewrite is a diagnostic and the panels were already examined.",
        "",
        "| Task | Model | Cap | Wording | Cases | YES | NO | Correct | Kept | Gained | Lost | Rewritten |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def margins(records):
    """Select a start, then retain its observed continuation on the same input."""
    import dense_budget_force as f

    qs = list(baseline.cases.cases())
    best, other = [records[k][f.e.ORDERS[0]] for k in (f.BEST, f.OTHER)]
    keys = [(q["identity"], q["step"], q["side"], q["above"]) for q in qs]
    gaps = dict(zip(keys, (a[0][1] for a in best), strict=True))
    out = {}
    for name in ("original", "at least", "less than", "difference", "reflected"):
        rows = []
        binary = set()
        ties = 0
        for q, key, a, b in zip(qs, keys, best, other, strict=True):
            i, d, s, above = key
            first = gaps[i, -d if name == "reflected" and not above else d, s, True]
            second = gaps[i, -d if name == "reflected" and above else d, s, False]
            if name == "original":
                yes = gaps[key] > 0
                ties += gaps[key] == 0
            elif name == "at least":
                yes = (first > 0) == above
                ties += first == 0
            elif name == "less than":
                yes = (second > 0) != above
                ties += second == 0
            else:
                yes = (first > second) == above
                ties += first == second
            token = f.YES if yes else f.NO
            if (q["gold"] == "YES") == yes:
                binary.add(key)
            taken = a if a[0][-1] == token else b
            if taken[0][-1] != token:
                raise ValueError("Missing selected continuation")
            rows.append(taken[1])
        stats = baseline.cases.assess(rows, 24)
        if not stats["solved"] <= binary:
            raise ValueError("Different initial token")
        out[name] = dict(stats, binary=binary, ties=ties)
    return out


def margin_rows(layout, records, stats):
    import dense_budget_force as f

    results = margins(records)
    base = results["original"]["solved"]
    keys = [
        (q["identity"], q["step"], q["side"], q["above"])
        for q in baseline.cases.cases()
    ]
    if base != stats["hits"][f.BEST]["solved"] or results["original"]["binary"] != {
        keys[i] for i in stats["binary"]
    }:
        raise ValueError("Changed two-way control")
    return [
        row(
            layout,
            rule,
            v["ties"],
            len(v["binary"]),
            len(v["grounded"]),
            len(v["solved"]),
            len(v["groups"]),
            len(v["solved"] - base),
            len(base - v["solved"]),
            sum(k[1] != 0 for k in v["binary"]),
            sum(k[1] != 0 for k in v["solved"]),
        )
        for rule, v in results.items()
    ]


def citation_row(layout, records, stats):
    from collections import Counter
    from decimal import Decimal

    import dense_budget_force as f

    branches = [records[m][f.e.ORDERS[0]] for m in (f.BEST, f.OTHER)]
    counts = Counter()
    hits = set()
    for i, (q, first, second) in enumerate(
        zip(baseline.cases.cases(), *branches, strict=True)
    ):
        want = f.YES if q["gold"] == "YES" else f.NO
        meta, reply = first if first[0][-1] == want else second
        if meta[-1] != want:
            raise ValueError("Missing correct start")
        text, _, done = reply
        kind, fields = baseline.cases.n.d.e.task.action(text, done)
        if not done:
            counts["timeout"] += 1
        elif kind != "answer":
            counts["invalid"] += 1
        else:
            verdict, card, value = fields.split()
            if verdict != q["gold"]:
                raise ValueError("Verdict changed")
            key = (card == q["card"], Decimal(value) == Decimal(q["value"]) / 10)
            counts[key] += 1
            if all(key):
                hits.add(i)
    if hits != stats["oracle"] or sum(counts.values()) != 240:
        raise ValueError("Wrong bound")
    return row(
        layout,
        counts["timeout"],
        counts["invalid"],
        counts[False, False],
        counts[True, False],
        counts[False, True],
        counts[True, True],
    )
