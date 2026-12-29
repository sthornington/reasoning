"""Audit held-out tool decisions under opposite instructions at fixed evidence."""

from collections import Counter

import rule_anchor_errors as errors
from followups import row
from width_study import read

e, g = errors.e, errors.g
STAGES = ("minimal", "detour", "missing", "unfinished", "judgment", "citation")
FIELDS = ("All searches", "All readings")


def outcome(question, actions, directory, catalog, limit):
    grade = e.score(question, actions, catalog, limit, directory)
    kind, key, _ = actions[-1]
    if grade["minimal"]:
        stage = "minimal"
    elif grade["correct"]:
        stage = "detour"
    elif not grade["sufficient"]:
        stage = "missing"
    elif kind != "answer":
        stage = "unfinished"
    elif key.split()[0] != e.target(question, catalog):
        stage = "judgment"
    else:
        stage = "citation"
    return stage, grade["cut"], actions[0][0] == "cutoff", kind == "invalid"


def audit(doc, panels, limit, expected, *, cutoffs=None, outcomes=None):
    totals = {k: Counter() for k in FIELDS}
    strict = {k: set() for k in FIELDS}
    complete = {k: set() for k in FIELDS}
    seen = {}
    for label, suffix, (questions, book, cat) in zip(
        ("first", "second"), ("A", "B"), panels, strict=True
    ):
        for q, rec in zip(questions, doc[label]["rows"], strict=True):
            reading = q["need"] == "read"
            field = FIELDS[int(reading)]
            part = ("Read " if reading else "Search ") + suffix
            uid = q["name"], q["condition"], q["above"]
            key = part, uid
            if rec["uid"] != q["uid"] or key in seen or type(q["above"]) is not bool:
                raise ValueError("Mismatched catalog decision")
            stage, cutoff, early, invalid = outcome(q, rec["actions"], book, cat, limit)
            if outcomes is not None:
                outcomes[key] = (stage, cutoff, early, invalid)
            counts = totals[field]
            counts[stage] += 1
            counts["cutoff"] += int(cutoff)
            counts["early"] += int(early)
            counts["invalid"] += int(invalid)
            if cutoffs is not None and cutoff:
                cutoffs[key] = early
            if stage == "minimal":
                strict[field].add(key)
            seen[key] = (
                {k: v for k, v in q.items() if k not in ("uid", "q", "above")},
                e.target(q, cat),
            )
    for (part, (name, condition, side)), (evidence, target) in seen.items():
        other = part, (name, condition, not side)
        if other not in seen or seen[other][0] != evidence or seen[other][1] == target:
            raise ValueError("Expected the same evidence and opposite decisions")
    for field in FIELDS:
        count = sum(totals[field][k] for k in STAGES)
        if (count, strict[field]) != expected[field]:
            raise ValueError("Independent audit disagrees with benchmark")
        for part, (name, condition, side) in strict[field]:
            if side and (part, (name, condition, False)) in strict[field]:
                complete[field].add((part, name, condition))
    return totals, complete


def teacher(mode):
    return {
        "first": read(g.t.task.marker("teacher", mode)),
        "second": read(g.marker("teacher", mode))["data"],
    }


def report(records):
    panels = errors.panels("direct")
    stages, pairs = [], []
    reference = {}
    short = {}
    losses = []
    for name, budget, doc, scores in records:
        cutoffs = {}
        counts, wins = audit(doc, panels, budget, scores, cutoffs=cutoffs)
        if budget == 24:
            short[name] = scores
        if name == "120B":
            reference[budget] = wins
        for field in FIELDS:
            label = field.split()[1].capitalize()
            if budget == 768:
                old = short[name][field][1]
                lost = old - scores[field][1]
                timed = lost & cutoffs.keys()
                losses.append(
                    row(
                        name,
                        label,
                        len(old),
                        len(old) - len(lost),
                        len(lost),
                        len(timed),
                        sum(cutoffs[k] for k in timed),
                        len(lost - timed),
                    )
                )
            c = counts[field]
            stages.append(
                row(
                    name,
                    budget,
                    label,
                    *(c[k] for k in STAGES),
                    c["cutoff"],
                    c["early"],
                    c["invalid"],
                )
            )
            target = reference[budget][field]
            now = wins[field]
            pairs.append(
                row(
                    name,
                    budget,
                    label,
                    scores[field][0] // 2,
                    len(now),
                    len(target),
                    len(target & now),
                    len(target - now),
                    len(now - target),
                )
            )
    return [
        "### Can the model reverse its answer with the same evidence?",
        "",
        "Each pair holds the topic, threshold, available evidence and lookup requirements fixed. One question asks whether a measurement reaches the threshold and the other asks whether it falls below. Both answers must cite the correct sources and values using the required calls. Teacher comparisons match the budget and task instructions, with each model using its own chat template. Several pairs share a topic.",
        "",
        "| Model | Tokens | Task | Pairs | Solved | Teacher | Kept | Missed | Student only |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *pairs,
        "",
        "The next table counts individual decisions. The first six counts are mutually exclusive. Strict is the original score. Detour has the correct decision and supporting details with extra calls or a different order. Missing means at least one required lookup never succeeded. With all evidence available, Unfinished means there was no valid answer, Judgment means a wrong verdict, and Citation means the verdict was right but the supporting details were wrong.",
        "",
        "The last three counts overlap those outcomes. Cutoff means a reply exhausted the token allowance. On first counts the subset that ran out before making even one valid action. Invalid counts rejected replies at any step.",
        "",
        "| Model | Tokens | Task | Strict | Detour | Missing | Unfinished | Judgment | Citation | Cutoff | On first | Invalid |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *stages,
        "",
        "Of the individual successes at 24 tokens, how many survived the switch to deliberation? Cutoff counts losses that reached the token limit. On first counts the subset that never finished the first action. Other losses ended without a cutoff.",
        "",
        "| Model | Task | Solved at 24 | Kept at 768 | Lost | Cutoff | On first | Other losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *losses,
        "",
    ]


FAILURES = ("cutoff", "invalid", "answer", "source", "argument", "later")


def route(q, actions, book, cat, limit):
    tool = e.NEEDS[q["need"]][0]
    score = e.score(q, actions, cat, limit, book)
    if score["minimal"]:
        if not score["first"]:
            raise ValueError("Incorrect first action counted as solved")
        return tool, "solved"
    if score["first"]:
        return tool, "later"
    first = actions[0][0]
    if first in ("facts", "web"):
        return tool, ("argument" if first == tool else "source")
    if first not in ("cutoff", "invalid", "answer"):
        raise ValueError("Invalid first action")
    return tool, first


def routes(doc, panels, limit, expected):
    found = {}
    for prefix, (qs, book, cat), label in zip(
        ("Search A", "Search B"), panels, ("first", "second"), strict=True
    ):
        for q, r in zip(qs, doc[label]["rows"], strict=True):
            if q["uid"] != r["uid"]:
                raise ValueError("Changed action sequence")
            if q["need"] == "read":
                continue
            k = prefix, (q["name"], q["condition"], q["above"])
            if k in found:
                raise ValueError("Duplicate search")
            found[k] = route(q, r["actions"], book, cat, limit)
    if (len(found), {k for k, v in found.items() if v[1] == "solved"}) != expected[
        "All searches"
    ]:
        raise ValueError("Changed search scores")
    return found


def changes(before, after, teacher, tool):
    for other in (after, teacher):
        if {k: v[0] for k, v in before.items()} != {k: v[0] for k, v in other.items()}:
            raise ValueError("Inconsistent tool requirements")
    keys = {k for k, v in before.items() if v[0] == tool}
    prior, now, goal = (
        {k for k in keys if values[k][1] == "solved"}
        for values in (before, after, teacher)
    )
    lost = prior - now
    gained = now - prior
    failures = Counter(after[k][1] for k in lost)
    if set(failures) - set(FAILURES):
        raise ValueError("Unaccounted loss")
    return [
        len(keys),
        len(prior),
        len(now),
        len(gained),
        sum(before[k][1] == "later" for k in gained),
        len(lost),
        *(failures[k] for k in FAILURES),
        len(goal),
        len(goal & now),
        len(goal - now),
    ]


def route_report(records, projection):
    panels = errors.panels("direct")
    cases = {
        (name, limit): routes(doc, panels, limit, scores)
        for name, limit, doc, scores in records
        if name in ("120B", "during", *projection)
    }
    controls = []
    for name in ("120B", "during", *projection):
        if (name, 768) not in cases:
            continue
        controls.append(((name, 24), (name, 768)))
        if name in projection[1:]:
            controls.append(((projection[0], 768), (name, 768)))
    lines = [
        row(*a, *b, tool, *changes(cases[a], cases[b], cases["120B", 768], tool))
        for a, b in controls
        for tool in ("facts", "web")
    ]
    return [
        "### Which lost searches failed on the first request?",
        "",
        "Each row compares the same cases grouped by the first required tool. A database call uses facts and a monthly archive request uses web. Changing from 24 to 768 tokens also changes the instructions. The rows with 768 on both sides isolate a change of deployment.",
        "",
        "Later gains count the gains where the earlier system had already made the correct first call. The six columns after Lost partition those losses by the new system's first failure. Answer means a verdict before any lookup. Source means the wrong tool. Argument means the right tool with the wrong input. Later means a correct first request followed by a failure. The final columns compare completed searches to the 120B teacher at 768 tokens.",
        "",
        "| From | Tokens | To | Tokens | Tool | Cases | Prior | Now | Gains | Later gains | Lost | Cutoff | Invalid | Answer | Source | Argument | Later | Teacher | Kept | Missed |",
        "|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def interaction(groups, short, long):
    """Sign flip each topic's change in edit effect between settings.

    Stack both observations per case in one family, reversing the short
    comparison so the difference of the two paired effects is the net.
    """
    from rule_family_stats import grouped

    first, second = (grouped(groups, *pair) for pair in (short, long))
    paired = [{(k, i) for k in topic for i in (0, 1)} for topic in groups]
    reference = {(k, 0) for k in short[1]} | {(k, 1) for k in long[0]}
    tested = {(k, 0) for k in short[0]} | {(k, 1) for k in long[1]}
    change = grouped(paired, reference, tested)
    return [[x[0] - x[1], *x[2:]] for x in (first, second, change)]


def settings(records, projection):
    from rule_joint_report import families

    scores = {(k, limit): s for k, limit, _, s in records}
    parent = projection[0]
    lines = []
    for arm in projection[1:-1]:
        if (arm, 768) not in scores:
            continue
        for i, field in enumerate(FIELDS):
            groups = families("direct", reading=bool(i))
            for label, mask in (
                ("All", set().union(*groups)),
                ("Teacher 768", scores["120B", 768][field][1]),
            ):
                values = interaction(
                    groups,
                    *[
                        tuple(scores[k, n][field][1] & mask for k in (parent, arm))
                        for n in (24, 768)
                    ],
                )
                for setting, (net, better, worse, tied, p) in zip(
                    ("Short", "Long", "Change"), values, strict=True
                ):
                    lines.append(
                        row(
                            arm,
                            field,
                            label,
                            setting,
                            net,
                            better,
                            worse,
                            tied,
                            f"{p:.6g}",
                        )
                    )
    if not lines:
        return []
    return [
        "### Does the signed edit help the same topics under deliberation?",
        "",
        "Each edit is compared with Half High on the same two catalogs. Net is the change in completed decisions. Short uses 24 tokens and Long uses the deliberation prompt with 768 tokens. Change subtracts the Short effect from the Long effect within each topic. Teacher 768 restricts both settings to the same cases solved by the deliberating teacher.",
        "",
        "Better, Worse and Tied count the signs of the 24 topic totals. The exploratory two-sided p value flips the sign of each topic total as a unit, keeping both response settings paired for Change. The tests assume symmetric effects under the null. The catalogs have been reused and these comparisons have no adjustment for multiple testing.",
        "",
        "| File | Task | Subset | Setting | Net | Better | Worse | Tied | Grouped p |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]
