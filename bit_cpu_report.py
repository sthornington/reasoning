"""Aggregate cross-runtime checks on single-slot, direct GGUF answers."""

from itertools import combinations

import bit_cpu as study
import bit_deploy as d
from condition_report import interval
from followups import row
from width_study import read


def counts(rows):
    if len(rows) != 180:
        raise ValueError("Expected 20 complete families")
    right = [r["right"] for r in rows]
    triples = [right[i : i + 3] for i in range(0, 180, 3)]
    return [
        sum(r["first"] for r in rows),
        sum(r["done"] for r in rows),
        sum(right),
        sum(all(t) for t in triples),
        *(sum(sum(t) for t in triples[j::3]) for j in range(3)),
    ]


def sensitivity(rows, questions):
    """Each correct pair requires changing the output after changing one input."""
    if len(rows) != 180 or [r["uid"] for r in rows] != [q.uid for q in questions]:
        raise ValueError("Unmatched family")
    starts, depths = [], []
    for idx in range(0, 180, 9):
        block = questions[idx : idx + 9]
        if len({q.prefix for q in block}) != 1 or len({q.gold for q in block}) != 9:
            raise ValueError("Missing counterfactual contrast")
        answers = [r["right"] for r in rows[idx : idx + 9]]
        starts.extend(sum(answers[i : i + 3]) for i in range(0, 9, 3))
        depths.extend(sum(answers[i::3]) for i in range(3))
    return [sum(v >= n for v in scores) for scores in (starts, depths) for n in (2, 3)]


def joint_changes(rows, questions):
    """Index exact three- and four-question successes in each start × depth grid."""
    sensitivity(rows, questions)
    return joint_grid([r["right"] for r in rows], questions, (2, 4, 6))


def joint_grid(hits, questions, levels):
    width = 3 * len(levels)
    if (
        len(set(levels)) != len(levels)
        or len(levels) < 2
        or (not questions or len(hits) != len(questions) or len(hits) % width)
    ):
        raise ValueError("Incomplete depth panel")
    triples, squares = set(), set()
    for offset in range(0, len(questions), width):
        grid = questions[offset : offset + width]
        if len({q.prefix for q in grid}) != 1 or len({q.gold for q in grid}) != width:
            raise ValueError("Unmatched questions")
        starts = [q.box for q in grid[:3]]
        if len(set(starts)) != 3 or [q.box for q in grid] != starts * len(levels):
            raise ValueError("Starting routes changed across depths")
        for i, q in enumerate(grid):
            if not q.uid.endswith(f"-{levels[i // 3]}-{i % 3}"):
                raise ValueError("Unordered start and depth")
        for a, b in combinations(range(len(levels)), 2):
            for j, k in combinations(range(3), 2):
                cells = (offset + 3 * x + y for x in (a, b) for y in (j, k))
                right = tuple(i for i in cells if hits[i])
                triples.update(combinations(right, 3))
                if len(right) == 4:
                    squares.add(right)
    return triples, squares


def joint_rows(part, trials, reference, titles):
    if reference not in trials:
        return []
    questions = study.groups()[part]
    base, _ = joint_changes(trials[reference], questions)
    result = []
    for arm, answers in trials.items():
        matched, squares = joint_changes(answers, questions)
        result.append(
            row(
                part,
                titles[arm],
                len({group[0] // 9 for group in matched}),
                len(matched),
                len(base & matched),
                len(base - matched),
                len(matched - base),
                len(squares),
            )
        )
    return result


def joint_table(entries, title, parent):
    if not entries:
        return []
    return [
        f"### {title}",
        "",
        "A shortcut that returns the first output in the final table for every request scores 20 of 180. Choosing the first output at the requested step scores 60 without using the start. These are mathematical controls for this task design.",
        "",
        "For each correct answer we require two other correct answers on the same tables. One changes only the start, the other only the depth. The fourth question changes both. All four answers differ. Groups overlap, so we also count distinct families with at least one successful trio.",
        "",
        f"Kept, lost and new compare identical trios against {parent}. Four counts complete sets of four, once per set. These exploratory checks can still pass by chance.",
        "",
        "| Panel | File | Families /20 | Trios /720 | Kept | Lost | New | Four /180 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *entries,
        "",
    ]


def paired(before, after):
    if len(before) != 180 or [r["uid"] for r in before] != [r["uid"] for r in after]:
        raise ValueError("Unmatched panels")
    a, b = [{r["uid"] for r in rows if r["right"]} for rows in (before, after)]
    changes = [int(r["uid"] in b) - int(r["uid"] in a) for r in before]
    shifts = [100 * sum(changes[i : i + 9]) / 9 for i in range(0, 180, 9)]
    return (
        len(a & b),
        len(a - b),
        len(b - a),
        f"{100 * (len(b) - len(a)) / 180:+.2f}",
        interval(shifts) if any(shifts) else "No net changes by family",
    )


def common(reference, base, after):
    if len(reference) != 180 or any(
        a["uid"] != b["uid"] or a["uid"] != c["uid"]
        for a, b, c in zip(reference, base, after, strict=True)
    ):
        raise ValueError("Inconsistent precision runs")
    ref, prior, new = [
        {i for i, r in enumerate(rows) if r["right"]}
        for rows in (reference, base, after)
    ]
    shared = ref & new
    return [
        len(ref),
        len(shared),
        *[sum(i // 3 % 3 == j for i in shared) for j in range(3)],
        len(shared - prior),
        len((ref & prior) - new),
    ]


def report():
    totals = []
    joint = []
    preserved = []
    contrasts = []
    changes = []
    reference = None
    for part in study.PARTS:
        trials = {}
        for arm in (*study.ORDER, *d.SORTED, *d.SELECTED):
            dest = study.path(arm, part)
            if not dest.is_file():
                continue
            spec = study.plan(arm, part)
            rows = study.checked(read(dest), spec)
            trials[arm] = rows
            contrasts.append(
                row(part, d.ARMS[arm], *sensitivity(rows, study.groups()[part]))
            )
            expected = "–"
            if part == "repeat" and arm in ("aligned", *d.m.EDITS):
                if reference is None:
                    reference = d.m.verified(read(d.m.MARKER))["scores"]
                expected = reference[arm]["replication"]["hits"]
            totals.append(
                row(
                    part,
                    d.ARMS[arm],
                    f"{spec['model']['bytes']:,}",
                    expected,
                    *counts(rows),
                )
            )
        joint.extend(joint_rows(part, trials, "wide", d.ARMS))
        if {"wide", "aligned"} <= trials.keys():
            for arm, answers in trials.items():
                if arm != "wide":
                    preserved.append(
                        row(
                            part,
                            d.ARMS[arm],
                            *common(trials["wide"], trials["aligned"], answers),
                        )
                    )
        for before, after in (
            ("aligned", "mapped"),
            ("weak", "mapped"),
            ("random", "mapped"),
            ("shuffled", "aligned"),
            ("wide", "aligned"),
            ("wide", "mapped"),
            *(("aligned", k) for k in d.SORTED),
            *(("aligned", k) for k in d.SELECTED),
            ("order-level", "order-contrast"),
            ("order-placebo", "order-contrast"),
            *(("order-blocks", k) for k in d.SORTED if k != "order-blocks"),
            ("order-random", "order-energy"),
            ("order-energy", "order-spread"),
            ("order-energy", "order-profile"),
        ):
            if {before, after} <= trials.keys():
                changes.append(
                    row(
                        part,
                        d.ARMS[before],
                        d.ARMS[after],
                        *paired(trials[before], trials[after]),
                    )
                )
    if not totals:
        return []
    out = [
        "### Do precision choices survive a single-user export?",
        "",
        "Every file has 3.43B parameters. Repeat reuses the 20 replication families from the precision map. Fresh uses 20 new families with the same instructions. Each family tests three starting letters at each of three depths. BF16 counts correct first tokens in the earlier reconstruction of the stored weights. A dash means no reconstruction score here.",
        "",
        "The deployed GGUF files run on three CPU cores, one request at a time. First counts correct initial tokens. Done counts replies that finish within three generated tokens. Right requires a finished, exact letter after trimming spaces. All three counts depths where all three starts succeeded together. This short direct test does not measure deliberation or give a budget-matched comparison with the teacher.",
        "",
        "| Panel | File | Bytes | BF16 /180 | First /180 | Done /180 | Right /180 | All three /60 | 2 steps /60 | 4 steps /60 | 6 steps /60 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "How often did two or three different correct answers follow a change to one instruction? Each group varies either the starting letter at a fixed depth or the depth at a fixed start. Every group has three distinct answers. A constant guess cannot get two right. Passing this check alone cannot rule out guessing or shortcuts.",
        "",
        "| Panel | File | Starts ≥2 /60 | Starts 3 /60 | Depths ≥2 /60 | Depths 3 /60 |",
        "|---|---|---:|---:|---:|---:|",
        *contrasts,
        "",
    ]
    if changes:
        out += [
            "Kept, lost and new count exact finished replies when moving from the first file to the second. The exploratory 95% interval resamples 20 whole families 2,000 times. Random and weak have exactly the same storage cost as mapped.",
            "",
            "| Panel | From | To | Kept | Lost | New | Net pp | 95% interval, pp |",
            "|---|---|---|---:|---:|---:|---:|---|",
            *changes,
            "",
        ]
    if preserved:
        out += [
            "Which Q4 answers survived lower precision? Only examples solved by the full Q4 file count here. The last two columns compare against aligned Q2 on that subset. The depth breakdown is exploratory.",
            "",
            "| Panel | File | Q4 right | Kept | 2 steps | 4 steps | 6 steps | Recovered from Q2 | Lost from Q2 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *preserved,
            "",
        ]
    return out + joint_table(
        joint, "Does sorting preserve responses to both instructions?", "3.43B Q4"
    )
