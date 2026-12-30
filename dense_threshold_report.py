"""Count only matched cases when changing a threshold, wording and operator."""

from collections import Counter

import dense_scale_pairs as p
import dense_threshold as t
from followups import row
from width_study import read

s = t.s
MAIN, OTHER, READ = GROUPS = ("Search", "Other month", "Reading")


def groups(book):
    pools = {task: set() for task in GROUPS}
    high = set()
    for q in s.panel(book, "first"):
        if not q["above"]:
            continue
        other = q["observation"] and q["observation"] != q["month"]
        task = READ if q["need"] == "read" else OTHER if other else MAIN
        key = (q["name"], q["condition"])
        pools[task].add(key)
        if s.e.target(q, book.catalog) == "YES":
            high.add(key)
    if [len(pools[tag]) for tag in GROUPS] != [36, 24, 12] or any(
        2 * len(keys & high) != len(keys) for keys in pools.values()
    ):
        raise ValueError("Unexpected search or reading split")
    return pools, high


def complete(scores):
    if set(scores) != set(s.LABELS):
        raise ValueError("Missing wording")
    solved = []
    for label in s.LABELS:
        panel = scores[label]
        good = set()
        for key in ("minimal", "reading"):
            wins = panel[key]
            pairs = {(n, c) for n, c, above in wins if above and (n, c, False) in wins}
            if key == "minimal" and pairs != panel["pairs"]:
                raise ValueError("Incomplete pair")
            good.update(pairs)
        solved.append(good)
    return set.intersection(*solved)


def comparisons(hits, before, teacher):
    return (
        len(hits & teacher),
        len(teacher - hits),
        len(hits - teacher),
        len((hits - before) & teacher),
        len((before - hits) & teacher),
    )


def paired_records(book, search, high, wins):
    """Match the two opposite truths at the same threshold and evidence setting."""
    by_threshold = {}
    for i in range(0, len(book.TOPICS), 2):
        a, b = book.TOPICS[i : i + 2]
        if book.thresholds[a] != book.thresholds[b]:
            raise ValueError("Threshold mismatch")
        for c in s.g.CONDITIONS:
            if c == "reading":
                continue
            left, right = (a, c), (b, c)
            if (left in high) == (right in high):
                raise ValueError("No reversal across records")
            by_threshold[i, c] = (left, right)
    flat = [k for pair in by_threshold.values() for k in pair]
    if len(flat) != len(search) or set(flat) != search:
        raise ValueError("Incomplete matched records")
    return sum(a in wins and b in wins for a, b in by_threshold.values())


def audit(book, data, search, high, wins):
    decisions = {}
    for label in s.LABELS:
        cases = s.panel(book, label)
        for q, entry in zip(cases, data[label]["rows"], strict=True):
            if q["need"] == "read":
                continue
            key = (q["name"], q["condition"])
            ix = (key, label, q["above"])
            if ix in decisions or entry["uid"] != q["uid"] or key not in search:
                raise ValueError("Unexpected independent trajectory")
            actions = entry["actions"]
            failure = p.audit.card_failures.reason(q, actions, book.catalog)
            decisions[ix] = (
                (actions[-1][1].split()[0], s.e.target(q, book.catalog))
                if failure in ("pass", "decision")
                else None
            )
    counts = Counter()
    for key in search:
        codes = {
            p.outcome(decisions[key, l, True], decisions[key, l, False])
            for l in s.LABELS
        }
        if (codes == {"both"}) != (key in wins):
            raise ValueError("Pair scores changed on replay")
        code = (
            "missing"
            if codes & {"one", "neither"}
            else next(iter(codes))
            if len(codes) == 1
            else "mixed"
        )
        counts[key in high, code] += 1
    return [
        tuple(
            counts[side, tag]
            for tag in ("missing", "both", "reversed", "no", "yes", "mixed")
        )
        for side in (True, False)
    ]


def report():
    if not t.h.marker(t.LAYOUTS[0], t.h.CHOSEN).exists():
        return []
    book = s.b.load()
    pools, high = groups(book)
    old, new = {}, {}
    for role in t.ROLES:
        if not t.original(role)[0].exists():
            continue
        old[role] = complete(t.reference(role))
        if t.marker(role).exists():
            new[role] = complete(t.checked(role))
        if not (old[role] | new.get(role, set())) <= set.union(*pools.values()):
            raise ValueError("Unrecognized case")
    rows, matched, references, costs, records, breakdown = [], [], [], [], [], []
    search_cases = pools[MAIN] | pools[OTHER]
    for role, previous in old.items():
        pairs = paired_records(book, search_cases, high, previous)
        records.append(row(role, pairs, 30 - pairs))
        counts = audit(
            book, read(t.original(role)[0])["data"], search_cases, high, previous
        )
        for sign, stats in zip(("At least", "Below"), counts, strict=True):
            breakdown.append(row(role, sign, *stats))
        is_student = role not in (*s.TEACHERS, t.WIDE)
        start = role.split("-")[0] + "-" + t.h.START if is_student else role
        search = previous & search_cases
        short = old[t.SHORT] & search_cases
        rows.append(
            row(
                role,
                len(search & high),
                len(search - high),
                len(search & short),
                len({i[0] for i in search}),
                len(previous & pools[READ]),
            )
        )
        if role not in new:
            continue
        for task, keys in pools.items():
            a, b = previous & keys, new[role] & keys
            both = a & b
            before = old[start] & new[start] & keys
            matched.append(
                row(
                    role,
                    task,
                    len(keys),
                    len(a),
                    len(b),
                    len(both),
                    len(a - b),
                    len({k[0] for k in both}),
                    len(both - before),
                    len(before - both),
                )
            )
            if role in s.TEACHERS:
                continue
            for ref in s.TEACHERS:
                if ref in new:
                    gold = old[ref] & new[ref] & keys
                    references.append(
                        row(
                            role, task, ref, len(gold), *comparisons(both, before, gold)
                        )
                    )
        if role not in s.TEACHERS:
            data = read(t.marker(role))["data"]
            costs.append(
                row(
                    role,
                    f"{sum(data['buffers'].values()):,.2f}",
                    f"{sum(data[l]['seconds'] for l in s.LABELS):.2f}",
                )
            )
    lines = [
        "### Which measurements did the teacher and students get right in both wordings?",
        "",
        "On the separate year the 60 search pairs split evenly by whether the measurement met the original threshold. Each correct pair needs both directions and both wordings. Records counts distinct exhibits among successful searches. There are 12 exhibits, each with five search conditions and one reading condition. Rows can share most of their data.",
        "",
        "Teacher uses 24 tokens per action like the students. Teacher-work is a separate 768-token reference when available. Short shared counts search pairs solved by the immediate teacher and the row model. Chosen is the layer 25 scale swap. Remove is the rank two correction.",
        "",
        "| File | At least /30 | Below /30 | Short shared | Records | Reading /12 |",
        "|---|" + "---:|" * 5,
        *rows,
        "",
        "### Could the model reverse its decision across two records at one threshold?",
        "",
        "This follow-up pairs the two records assigned to each original threshold in the same evidence condition. One measurement reaches the threshold and the other falls below it. A success requires correct lookups, citations and both opposite verdicts on both records under both wordings. The 30 comparisons share six pairs of records, each in five conditions. These are descriptive counts from the same data.",
        "",
        "| File | Complete /30 | Incomplete |",
        "|---|---:|---:|",
        *records,
        "",
        "The breakdown counts 30 single-record search pairs per side. Missing means at least one of the four questions failed to obtain or cite the right evidence with the required calls. The other columns require correct calls and citations throughout. Reversed means both answers were wrong in both wordings. Repeated no and yes require the same answer on all four questions. Mixed means the pattern changed with the wording.",
        "",
        "| File | Measurement | Missing | Complete | Reversed | Repeated no | Repeated yes | Mixed |",
        "|---|---|" + "---:|" * 6,
        *breakdown,
        "",
    ]
    if matched:
        lines.extend(
            [
                "### Can the decision follow a new threshold on the same evidence?",
                "",
                "The [threshold experiment](ACTIVATIONS.md#can-the-verdict-change-when-only-the-threshold-moves) changes only the number in the question. Old and New require four correct action sequences each, covering both directions in both wordings. Complete requires all eight. Dropped counts old successes that failed the change. Records counts the distinct exhibits in complete cases. Gained and Lost compare complete cases to Start on the same layout. Reference rows use themselves as Start.",
                "",
                "Search excludes distractor measurements. Other month covers the two conditions where a different month's measurement is visible and can suggest a different verdict after the change. Reading supplies both pieces of required evidence.",
                "",
                "| File | Test | Cases | Old | New | Complete | Dropped | Records | Gained | Lost |",
                "|---|---|" + "---:|" * 8,
                *matched,
                "",
            ]
        )
    if references:
        lines.extend(
            [
                "Only complete cases count in this comparison. Gained and Lost count changes among teacher successes relative to Start. The wider file serves as its own reference for these changes.",
                "",
                "| File | Test | Reference | Teacher | Kept | Missed | Extra | Gained | Lost |",
                "|---|---|---|" + "---:|" * 6,
                *references,
                "",
            ]
        )
    if costs:
        lines.extend(
            [
                "Buffers and total generation time on the changed thresholds include both wordings.",
                "",
                "| File | MiB | Seconds |",
                "|---|---:|---:|",
                *costs,
                "",
            ]
        )
    return lines
