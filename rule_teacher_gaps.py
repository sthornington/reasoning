"""Trace identical teacher successes across the wider student, cut and repair."""

from collections import Counter

import rule_transfer_pairs as pairs
import rule_transfer_work as work
from followups import row
from rule_joint_report import categories
from width_study import read

TRIO = ("during", "half-high", "contrast-site")
OTHERS = ("aligned24-alone", "depth-high", "depth-low", "half-low")
SKILLS = ("balance", "order", "grid", "logic", "riddle", "rule")


def partition(target, wide, cut, edit):
    bins = Counter((i in wide, i in cut, i in edit) for i in target)
    return [
        len(target),
        *(bins[bool(j & 4), bool(j & 2), bool(j & 1)] for j in range(7, -1, -1)),
    ]


def common_misses(target, scores):
    if not scores:
        raise ValueError("No students")
    return target.difference(*scores)


def attribution(misses, trace):
    counts = Counter()
    for i in misses:
        stage, cutoff, early, invalid = trace[i]
        if stage not in pairs.STAGES or stage == "minimal" or (early and not cutoff):
            raise ValueError("Invalid common failure")
        counts[stage] += 1
        counts["cutoff"] += int(cutoff)
        counts["early"] += int(early)
        counts["invalid"] += int(invalid)
    return [
        len(misses),
        *(counts[k] for k in (*pairs.STAGES[1:], "cutoff", "early", "invalid")),
    ]


def same_export(a, b):
    if a["budget"] != 768 or any(
        not a[k] or a[k] != b[k] for k in ("budget", "model", "adapter")
    ):
        raise ValueError("Unmatched model or budget")


def shorter(misses, direct, immediate):
    a, b = misses & direct, misses & immediate
    return [len(misses), len(a - b), len(b - a), len(a & b), len(misses - (a | b))]


def recovered(target, original, new, misses, traces, short):
    if (
        not misses <= target - original
        or not (target | original | new) <= traces.keys()
    ):
        raise ValueError("Invalid search populations")
    early = {k for k in misses if traces[k][2]}
    other = misses - early
    unseen = misses.difference(*short)
    return [
        len(target & original),
        len(target & new),
        len((new - original) & target),
        len((original - new) & target),
        len(early),
        len(early & new),
        len(other),
        len(other & new),
        len(unseen),
        len(unseen & new),
    ]


def report(scores=None):
    import rule_budget_panel as panel
    import rule_transfer_stop as stop

    group = ("teacher", *TRIO, *OTHERS)
    if not all(panel.marker(k).is_file() for k in group) or not all(
        work.marker(k).is_file() for k in TRIO
    ):
        return []
    if scores is None:
        scores = {k: categories("fresh", panel.checked(k)[1]) for k in group}
    rows, coverage, errors = [], [], []
    for skill in ("Unaided", *SKILLS, "evidence", "games"):

        def hits(k, skill=skill):
            table = scores[k]
            if skill == "Unaided":
                return {(s, v) for s in SKILLS for v in table[s][1]}
            return table[skill][1]

        goal = hits("teacher")
        tri = [hits(k) for k in TRIO]
        rows.append(row(skill, *partition(goal, *tri)))
        values = [hits(k) for k in group[1:]]
        missing = common_misses(goal, values)
        coverage.append(
            row(
                skill,
                len(goal),
                len(goal - values[0]),
                len(common_misses(goal, tri)),
                len(missing),
            )
        )
    target = categories("direct", work.work.target(work.work.MODE))
    catalog = pairs.errors.panels("direct")
    tools = {}
    traces = {}
    short = {}
    responses = []
    reserved = {}
    recoveries = []
    for k in TRIO:
        tables = categories("direct", work.checked(k)[0])
        doc = read(work.marker(k))
        same_export(read(panel.marker(k))["plan"], doc["config"])
        traces[k] = {}
        pairs.audit(doc["data"], catalog, 768, tables, outcomes=traces[k])
        tools[k] = tables
        if stop.marker(k, "immediate").exists():
            short[k] = [
                categories("direct", work.direct(k)),
                categories("direct", stop.checked(k, "immediate")[0]),
            ]
            if stop.marker(k, "reserve").exists():
                result, data = stop.checked(k, "reserve")
                reserved[k] = categories("direct", result)
                pairs.audit(data, catalog, 768, reserved[k])
    for field in pairs.FIELDS:
        goal = target[field][1]
        trio = [tools[k][field][1] for k in TRIO]
        rows.append(row(field, *partition(goal, *trio)))
        misses = common_misses(goal, trio)
        for k in TRIO:
            errors.append(row(field, k, *attribution(misses, traces[k])))
            if k in reserved:
                recoveries.append(
                    row(
                        field,
                        k,
                        *recovered(
                            goal,
                            tools[k][field][1],
                            reserved[k][field][1],
                            misses,
                            traces[k],
                            [v[field][1] for v in short[k]],
                        ),
                    )
                )
        if set(short) == set(TRIO):
            for k in TRIO:
                responses.append(
                    row(field, k, *shorter(misses, *(v[field][1] for v in short[k])))
                )
            pooled = [
                set().union(*(short[k][j][field][1] for k in TRIO)) for j in (0, 1)
            ]
            responses.append(row(field, "Any", *shorter(misses, *pooled)))
    return [
        "### Which teacher successes did all three deployments miss?",
        "",
        "Each row partitions the same 120B successes at 768 tokens per question or turn. W is the wider student, H is Half High and E is its layer 22 edit. The column W + E counts successes of those two alone. None means all three missed the case. The first six skills make up Unaided. Games require the exact final order and format. We checked that the same base and adapter files produced each system's reasoning and tool answers.",
        "",
        "| Skill | Teacher | All three | W + H | W + E | W only | H + E | H only | E only | None |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The wider coverage check adds Aligned 24 Alone, Depth High, Depth Low and Half Low. It counts only teacher successes missed by every indicated file. None of these counts represents a deployed ensemble. Different answers to the same question do not supply a rule for choosing the right answer.",
        "",
        "| Skill | Teacher | Missed by W | Missed by all three | Missed by all seven |",
        "|---|---:|---:|---:|---:|",
        *coverage,
        "",
        "For searches and readings missed by all three, we rescored the recorded actions. Detour reached a supported answer by a longer route. Missing lacks sufficient evidence. Unfinished, Judgment and Citation distinguish failures after sufficient evidence was available. The last three counts overlap those outcomes. Early means the first request exhausted its token allowance.",
        "",
        "| Skill | File | Shared misses | Detour | Missing | Unfinished | Judgment | Citation | Cutoff | Early | Invalid |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *errors,
        "",
        "On the same shared misses, Direct used the short instruction and Immediate closed the work field under the longer instruction. Both allowed 24 tokens per action. Any counts each case once per condition if any of the three files solved it. This retrospective comparison selects cases on long-budget failure and cannot estimate the overall benefit of changing the instruction.",
        "",
        "| Skill | File | Shared misses | Direct only | Immediate only | Both | Neither |",
        "|---|---|---:|---:|---:|---:|---:|",
        *responses,
        "",
        *(
            [
                "The [reserved action test](ACTIVATIONS.md#can-reserving-time-for-a-tool-action-recover-the-missing-decisions) keeps the 768-token limit. Prior, Now, Gained and Lost track all teacher successes. The remaining columns cover shared misses only. Early marks a first-request timeout in the original run and Other covers the remaining misses. Neither short overlaps those two groups and counts cases that this file failed under both shorter instructions. Each adjacent Recovered counts complete successes after reserving room for the action.",
                "",
                "| Skill | File | Prior | Now | Gained | Lost | Early | Recovered | Other | Recovered | Neither short | Recovered |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *recoveries,
                "",
            ]
            if recoveries
            else []
        ),
    ]
