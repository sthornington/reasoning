"""Reconcile opposite questions with every independent tool trajectory."""

from collections import Counter

import dense_route_audit as audit
import dense_sensitivity_trial as adapted
from followups import row
from width_study import read

g = audit.g
TESTS = {"search": ("Search", 96), "reading": ("Read", 24)}
OUTCOMES = ("both", "yes", "no", "reversed", "one", "neither")


def keys(task, catalog):
    name, n = TESTS[task]
    sides = {}
    for suffix, panel in (("A", g.t.task), ("B", g)):
        for q in panel.panel():
            if (task == "reading") != (q["need"] == "read"):
                continue
            key = (name + " " + suffix, (q["name"], q["condition"]))
            arm = q["above"]
            if type(arm) is not bool or arm in sides.setdefault(key, {}):
                raise ValueError("Missing or duplicate comparison")
            sides[key][arm] = q
    if len(sides) != n:
        raise ValueError("Changed evidence panel")
    for pair in sides.values():
        a, b = pair[True], pair[False]
        if (
            {k: v for k, v in a.items() if k not in ("above", "q", "uid")}
            != {k: v for k, v in b.items() if k not in ("above", "q", "uid")}
            or a["q"] == b["q"]
            or {g.e.target(q, catalog) for q in (a, b)} != {"YES", "NO"}
        ):
            raise ValueError("Unmatched evidence or verdicts")
    return sides


def item(pair, above):
    source, key = pair
    return (source, (*key, above))


def paired(pairs, hits):
    if not hits <= {item(p, direction) for p in pairs for direction in (True, False)}:
        raise ValueError("Unexpected item")
    return {p for p in pairs if item(p, True) in hits and item(p, False) in hits}


def outcome(a, b):
    """Use None when the required calls or cited observations failed."""
    if a is None or b is None:
        return "neither" if a is None and b is None else "one"
    (x, u), (y, v) = a, b
    if {u, v} != {"YES", "NO"} or {x, y} - {u, v}:
        raise ValueError("Not opposite or not binary")
    if x == y:
        return x.lower()
    return "both" if x == u else "reversed"


def reconcile(file, catalog, panels, scores):
    records = {}
    data = read(file)["data"]
    for part, label, bench in (("first", "A", g.t.task), ("second", "B", g)):
        for q, rec in zip(bench.panel(), data[part]["rows"], strict=True):
            task = "reading" if q["need"] == "read" else "search"
            key = (TESTS[task][0] + " " + label, (q["name"], q["condition"]))
            arm = q["above"]
            uid = item(key, arm)
            if uid in records or panels[task][key][arm] != q or rec["uid"] != q["uid"]:
                raise ValueError("Changed question or order")
            steps = rec["actions"]
            reason = audit.card_failures.reason(q, steps, catalog)
            if (reason == "pass") != (uid in scores[task]):
                raise ValueError("Independent score did not replay")
            records[uid] = (
                (steps[-1][1].split()[0], g.e.target(q, catalog))
                if reason in ("pass", "decision")
                else None
            )
    result = {}
    for task, pairs in panels.items():
        outcomes = {
            key: outcome(records[item(key, True)], records[item(key, False)])
            for key in pairs
        }
        if {key for key, value in outcomes.items() if value == "both"} != paired(
            pairs, scores[task]
        ):
            raise ValueError("Opposite decisions did not replay")
        result[task] = outcomes
    return result


def preferences(before, after):
    if before.keys() != after.keys():
        raise ValueError("Changed comparison panel")
    cited = {"yes", "no", "both", "reversed"}
    if (set(before.values()) | set(after.values())) - set(OUTCOMES):
        raise ValueError("Unknown verdict")
    counts = Counter(
        (x, after[k]) for k, x in before.items() if x in cited and after[k] in cited
    )
    repeated = sum(counts[x, x] for x in ("yes", "no"))
    switched = counts["yes", "no"] + counts["no", "yes"]
    n = sum(counts.values())
    return (
        n,
        counts["no", "yes"],
        counts["yes", "no"],
        repeated,
        n - repeated - switched,
    )


def common_preferences(cc, cl, lc, ll):
    """Count uniform preferences determined by one factor on identical cases."""
    if not cc.keys() == cl.keys() == lc.keys() == ll.keys():
        raise ValueError("Changed comparison panel")
    by_draw = []
    for label in ("Search A", "Search B"):
        n = scale = groups = 0
        for k in cc:
            a, b, c, d = values = cc[k], cl[k], lc[k], ll[k]
            if k[0] != label or "one" in values or "neither" in values:
                continue
            n += 1
            if set(values) == {"yes", "no"}:
                scale += a == c and b == d
                groups += a == b and c == d
        by_draw.append((n, scale, groups))
    return by_draw


def switches(traces):
    cc, cl = ("conditional", "own"), ("conditional", "moved")
    lc, ll = ("local", "moved"), ("local", "own")
    if not {cc, cl, lc, ll} <= traces.keys():
        return []
    rows = []
    for swap, fixed, left, right in (
        ("scales", "Conditional groups", cc, cl),
        ("scales", "Local groups", lc, ll),
        ("groups", "Conditional scales", cc, lc),
        ("groups", "Local scales", cl, ll),
    ):
        for label in ("Search A", "Search B"):
            panels = [
                {k: v for k, v in traces[arm]["search"].items() if k[0] == label}
                for arm in (left, right)
            ]
            rows.append(row(swap, fixed, label, *preferences(*panels)))
    a, b = common_preferences(*(traces[key]["search"] for key in (cc, cl, lc, ll)))
    return [
        "### Which change flipped the verdict after correct retrieval?",
        "",
        "For each swap from Conditional to Local, include only search pairs with correct retrieval and citation on both questions in both files. The eligible pairs can differ between rows. No to yes counts cases where the first file said no twice and the second said yes twice. Same counts unchanged repeated verdicts. Other counts cases where at least one file used two different verdicts. Only the last category can include a successful pair.",
        "",
        "| Changed | Fixed | Draw | Eligible | No to yes | Yes to no | Same | Other |",
        "|---|---|---|" + "---:|" * 5,
        *rows,
        "",
        f"Requiring both citations in all four files leaves {a[0]} pairs on Search A and {b[0]} on Search B. Across these pairs, the repeated verdict changed only with the source of the scales in {a[1] + b[1]} cases and only with group selection in {a[2] + b[2]}. This filter selects on retrieval success and does not measure the effect on the full task.",
        "",
    ]


def changes(panels, gold, deployments):
    rows = []
    for layout, versions in deployments.items():
        cases = {name: results for name, _, results in versions}
        if "directed" not in cases:
            continue
        for task, panel in panels.items():
            ref = paired(panel, gold[task])
            current = paired(panel, cases["directed"][task]) & ref
            for control in ("own", "center", "rotate"):
                if control not in cases:
                    continue
                other = paired(panel, cases[control][task]) & ref
                rows.append(
                    row(
                        layout,
                        task,
                        control,
                        len(current & other),
                        len(current - other),
                        len(other - current),
                        len(ref - (current | other)),
                    )
                )
    if not rows:
        return []
    return [
        "### Did the final projection recover different teacher successes?",
        "",
        "For the 93 search pairs and 24 reading pairs that the teacher solved, compare the Directed change with the original scale edit, the correction to the shared bias and the shuffled placement. A success requires correct decisions on both questions. A test of the directed change requires strictly more complete teacher search pairs than every control on both layouts, while preserving all teacher reading pairs the original scale edit kept.",
        "",
        "| Cut | Task | Control | Both files | Directed only | Control only | Neither |",
        "|---|---|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report(gold, wide, deployments):
    cat = read(g.h.x.h.SNAPSHOT)
    panels = {task: keys(task, cat) for task in TESTS}
    rows, details = [], []
    traces = {}

    def add(layout, arm, results, path=None):
        trace = reconcile(path, cat, panels, results) if path else None
        if trace:
            traces[layout, arm] = trace
        for task, pairs in panels.items():
            hits = results[task]
            yes = paired(pairs, hits)
            ref = paired(pairs, gold[task])
            other = paired(pairs, wide[task])
            rows.append(
                row(
                    layout,
                    arm,
                    task,
                    len(hits),
                    len(hits) - 2 * len(yes),
                    len(yes),
                    len(yes & ref),
                    len(ref - yes),
                    len(yes - ref),
                    len(other - yes),
                )
            )
            if trace:
                stats = Counter(trace[task].values())
                if sum(stats.values()) != len(pairs) or set(stats) - set(OUTCOMES):
                    raise ValueError("Unclassified pairs")
                details.append(
                    row(layout, arm, task, *(stats[code] for code in OUTCOMES))
                )

    add("120B", "teacher", gold)
    add("wider", "adapter", wide)
    for layout, versions in deployments.items():
        add(layout, "adapter", adapted.original(layout, adapted.v.TOOLS))
        for arm, file, scores in versions:
            add(layout, arm, scores, file)
    return [
        "### Did the verdict change when the question reversed?",
        "",
        "Each of 96 searches and 24 readings is asked twice with the same evidence. One question asks whether the value reaches a threshold and the other asks whether it falls below it. The two correct verdicts must differ. Hits counts individual correct replies. Single counts pairs with exactly one success. Both requires two successes. Kept, Missed and Extra compare complete pairs with the teacher. Wider missed counts the wider student's pairs lost. Adapter uses the earlier search weights on that layout.",
        "",
        "| Cut | File | Task | Hits | Single | Both | Kept | Missed | Extra | Wider missed |",
        "|---|---|---|" + "---:|" * 7,
        *rows,
        "",
        "We replayed each action against the required sources, lookup keys, card and measured value. For pairs with correct retrieval and citations on both questions, the first four columns separate two correct verdicts, a repeated yes, a repeated no and two wrong verdicts. The last two columns count pairs where only one or neither response reached a verdict with correct calls and citations. The six counts partition the panel. Repeating a verdict earns exactly one individual success in the first table.",
        "",
        "| Cut | File | Task | Both right | Both yes | Both no | Both wrong | One cited | Neither cited |",
        "|---|---|---|" + "---:|" * 6,
        *details,
        "",
        *switches(traces),
        *changes(panels, gold, deployments),
    ]
