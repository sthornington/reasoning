"""Aggregate the sealed sensor cases by lot, access and actual retained decisions."""

import random
from statistics import fmean

import rule_cold_room as c
from followups import row

d = c.d


def summarize(rows, book, access):
    def passed(lot, state):
        return rows[d.Case(lot, state, access)]["strict"]

    result = {k: set() for k in ("both", "withdrawn", "stable", "all")}
    for lot, rec in book.items():
        if passed(lot, "pass") and passed(lot, "fail"):
            result["both"].add(lot)
        if passed(lot, "withdrawn"):
            result["withdrawn"].add(lot)
        if passed(lot, rec["repeat"]) and passed(lot, "extra"):
            result["stable"].add(lot)
        if all(passed(lot, state) for state in d.STATES):
            result["all"].add(lot)
    result["decisions"] = {
        case.uid for case, v in rows.items() if case.access == access and v["strict"]
    }
    return result


def paired(left, right, keys):
    """Resample the same lots on both sides. Independent units are lots."""
    if not (left | right) <= set(keys) or len(set(keys)) != len(keys):
        raise ValueError("Mismatched families")
    delta = [int(x in left) - int(x in right) for x in keys]
    rng = random.Random(410829)
    values = sorted(fmean(rng.choices(delta, k=len(delta))) for _ in range(2000))
    return [
        len(left - right),
        len(right - left),
        *(f"{100 * x:+.1f}" for x in (fmean(delta), values[49], values[1949])),
    ]


def transitions(records, book, run):
    """Compare the same lot and evidence state with one record supplied."""
    openings = {}
    for case, item in zip(d.cases(book), run["rows"], strict=True):
        if case.access == "sheet":
            opening = tuple(item["actions"][0][:2])
            if openings.setdefault(case.lot, opening) != opening:
                raise ValueError("Sheet opening changed before bulletin")
    repeats = {lot for lot, action in openings.items() if action == ("FACT", lot)}
    result = []
    for state in d.STATES:

        def have(access, field, state=state):
            return {lot for lot in book if records[d.Case(lot, state, access)][field]}

        old, new = [have(k, "grounded") for k in d.ACCESS[:2]]
        result.append(
            (
                state,
                len(repeats),
                len(repeats & new),
                len(old),
                len(new),
                len(new - old),
                len(old - new),
                *(len(have(k, "unsupported")) for k in d.ACCESS),
            )
        )
    return result


def report():
    if not c.marker(c.TEACHER).exists():
        return []
    book = d.load()
    scores = {}
    totals = []
    families = []
    actions = []
    changes = []
    costs = []
    tests = []
    for name in c.ROLES:
        if not c.marker(name).exists():
            continue
        results, doc = c.checked(name)
        for mode, records in results.items():
            reference = c.TEACHER, "direct" if mode == "direct" else "deliberating"
            scores[name, mode] = {
                access: summarize(records, book, access) for access in d.ACCESS
            }
            for access in d.ACCESS:
                cases = [v for k, v in records.items() if k.access == access]
                current = scores[name, mode][access]
                goal = scores[reference][access]
                now = current["decisions"]
                target = goal["decisions"]
                totals.append(
                    row(
                        name,
                        mode,
                        access,
                        len(now),
                        len(target),
                        len(now & target),
                        len(target - now),
                        len(now - target),
                    )
                )
                actions.append(
                    row(
                        name,
                        mode,
                        access,
                        *(
                            sum(v[k] for v in cases)
                            for k in (
                                "opening",
                                "evidence",
                                "format",
                                "choice",
                                "grounded",
                                "unsupported",
                                "cutoff",
                            )
                        ),
                    )
                )
                families.append(
                    row(
                        name,
                        mode,
                        access,
                        *(
                            len(current[k])
                            for k in ("both", "withdrawn", "stable", "all")
                        ),
                        len(current["both"] & goal["both"]),
                        len(goal["both"] - current["both"]),
                    )
                )
            run = doc["runs"][mode]
            changes.extend(row(name, mode, *r) for r in transitions(records, book, run))
            seconds = "shared" if mode == "first" else f"{run['seconds']:.2f}"
            costs.append(
                row(
                    name,
                    mode,
                    sum(a[2] for v in run["rows"] for a in v["actions"]),
                    seconds,
                    f"{sum(doc['buffers'].values()):,.2f}" if "buffers" in doc else "–",
                )
            )
    for new, old in (
        (("during", "first"), ("during", "deliberating")),
        *(
            ((c.t.paired.ARMS[0], "deliberating"), (ref, "deliberating"))
            for ref in (c.t.paired.PARENT, *c.t.paired.ARMS[1:])
        ),
        ((c.t.tradeoff.ARMS[2], "deliberating"), (c.t.slope.ARMS[0], "deliberating")),
        (
            (c.t.tradeoff.ARMS[0], "deliberating"),
            (c.t.tradeoff.ARMS[1], "deliberating"),
        ),
    ):
        if new not in scores or old not in scores:
            continue
        for access in d.ACCESS:
            for metric in ("both", "withdrawn", "all"):
                tests.append(
                    row(
                        *new,
                        *old,
                        access,
                        metric,
                        *paired(
                            scores[new][access][metric],
                            scores[old][access][metric],
                            list(book),
                        ),
                    )
                )
    return [
        "### Can a smaller model find and use a corrected test result?",
        "",
        "The [sealed sensor trial](ACTIVATIONS.md#can-a-fresh-correction-change-which-sensor-the-model-buys) has 16 fictional lots, four evidence versions per lot and three starting conditions. Search supplies neither document, Sheet supplies prices and a test code, and Read supplies both documents. The tools are a private MCP registry and a simulated bulletin archive. The evaluation makes no public network requests.",
        "",
        "Direct allows 24 tokens per action. Deliberating allows 768. First reuses the student's deliberation through token 741 and closes only a first reply still working then. Its comparator is the deliberating teacher. Success requires the minimal correct lookups, decision, both source numbers and both errors or explicit missing markers. Kept, missed and added compare individual cases with the teacher.",
        "",
        "| File | Mode | Access | Solved /64 | Teacher | Kept | Missed | Added |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "Both requires correct decisions on both sides of a one-digit correction. Withdrawn requires an evidenced abstention. Stable requires the same correct decision with and without a newer warm-temperature report. All requires all four. The final columns compare the same correction pairs with the teacher.",
        "",
        "| File | Mode | Access | Both /16 | Withdrawn | Stable | All | Kept pairs | Missed pairs |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *families,
        "",
        "Each count below is out of 64. Opening requires the correct first tool and argument, or a five-field answer for Read. Evidence counts both required records available. Format counts syntactically valid final answers. Choice counts the right leading decision even when ungrounded. Grounded allows extra calls. Unsupported counts a purchase or rejection without the required sources or after withdrawal.",
        "",
        "| File | Mode | Access | Opening | Evidence | Format | Choice | Grounded | Unsupported | Cutoff |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *actions,
        "",
        "Each row compares the same 16 lots with the same underlying documents. Repeat counts Sheet openings that asked for the supplied price sheet again. The four states share that opening, so count it once per lot. Recovered counts repeats that still ended with the correct grounded answer. Search and Sheet allow extra calls here. Gains and losses track grounded answers when prices are supplied. The last three columns count unsupported decisions in Search, Sheet and Read respectively. The prompt, call history and available lookup budget can all affect decisions.",
        "",
        "| File | Mode | State | Repeat | Recovered | Search | Sheet | Gained | Lost | Unsupported Search | Unsupported Sheet | Unsupported Read |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
        *(
            [
                "Differences in percentage points favor the left file when positive. Each 95% interval resamples the 16 whole lots 2,000 times. A sample with no differences cannot establish population equivalence.",
                "",
                "| Left | Mode | Right | Mode | Access | Test | Gained | Lost | Difference | Lower | Upper |",
                "|---|---|---|---|---|---|---:|---:|---:|---:|---:|",
                *tests,
                "",
            ]
            if tests
            else []
        ),
        "Tokens count the work attributable to all 192 cases, including identical shared requests. Elapsed generation seconds reflect reuse of identical prompts, exclude MCP lookups and cannot be compared with a separate deployment on the First branch. Memory reports the student server buffers.",
        "",
        "| File | Mode | Charged tokens | Generation seconds | MiB |",
        "|---|---|---:|---:|---:|",
        *costs,
        "",
    ]
