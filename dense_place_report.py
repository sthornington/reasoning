"""Count place-value errors before and after the exact same supervised edit."""

import dense_place_trial as run
from followups import row

p = run.cases
SLICES = {"Conflict": p.CONFLICT, "Aligned": {-12, 12}, "Tenths": {-2, 2}}


def components(rows, limit):
    choices, good = set(), set()
    for q, reply in zip(p.cases(), rows, strict=True):
        v, _, _ = p.score(q, reply, limit)
        if v:
            choices.add(p.key(q))
        if v == q["gold"]:
            good.add(p.key(q))
    return choices, good


def parts(keys):
    return {name: {k for k in keys if k[1] in ds} for name, ds in SLICES.items()}


def compare(name, before, scores, teacher):
    record, losses = [], []
    parts_old, parts_now = (parts(v["solved"]) for v in (before, scores))
    for task in (*SLICES, "All", "Groups", "Sweeps"):
        if task in SLICES:
            old, now = parts_old[task], parts_now[task]
        else:
            key = "solved" if task == "All" else task.lower()
            old, now = before[key], scores[key]
        record.append(row(name, task, len(now), len(now - old), len(old - now)))
        for cap, hits in teacher.items():
            gold = parts(hits["solved"])[task] if task in SLICES else hits[key]
            losses.append(row(name, task, cap, len(gold), len(gold - now)))
    return record, losses


def report():
    entries, losses = [], []
    results, details, changes, costs = [], [], [], []
    teacher, originals = {}, {}
    for name in (run.TEACHER, *run.ARMS):
        if not run.marker(name).is_file():
            continue
        cfg, data, scores = run.experiment().checked(name)
        if name == run.TEACHER:
            teacher = scores
            entries.extend(
                (f"120B {cap}", data["trials"][cap]["rows"], int(cap), s)
                for cap, s in scores.items()
            )
        else:
            k, arm = run.ARMS[name]
            score = scores[run.t.FIRST]
            if arm == run.ORIGINAL:
                originals[k] = score
            delta, missed = compare(name, originals[k], score, teacher)
            changes.extend(delta)
            losses.extend(missed)
            entries.append((name, data["trials"][run.t.FIRST]["rows"], 24, score))
            for order in run.t.e.ORDERS:
                d = data["trials"][order]
                costs.append(
                    row(
                        name,
                        order,
                        cfg["parameters"],
                        cfg["bytes"],
                        f"{sum(data['buffers'].values()):.2f}",
                        d["tokens"],
                        f"{d['seconds']:.2f}",
                    )
                )
    for name, rows, limit, score in entries:
        valid, verdict = components(rows, limit)
        solved, grounded = score["solved"], score["grounded"]
        if verdict & grounded != solved:
            raise ValueError("Mismatched cited decisions")
        results.append(
            row(
                name,
                144 - len(valid),
                len(verdict),
                len(grounded),
                len(solved),
                len(score["groups"]),
                len(score["sweeps"]),
            )
        )
        for section in SLICES:
            v, right, cites, hits = (
                parts(x)[section] for x in (valid, verdict, grounded, solved)
            )
            details.append(
                row(name, section, 48 - len(v), len(right), len(cites), len(hits))
            )
    if not entries:
        return []
    lines = [
        "**Can the model compare numbers when the digits disagree?** [Place value](ACTIVATIONS.md#does-the-edited-student-respect-place-value) uses 144 fresh prompts on six exhibits. No additional fitting. A group requires both phrasings and both distractors for one value. A sweep requires correct cited decisions at all six values for a fixed exhibit, distractor and phrasing. Teacher labels give token budgets. Students have 24 tokens.",
        "",
        "| File | Invalid | Verdict | Citation | Both /144 | Groups /36 | Sweeps /24 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        "Each set has 48 questions. Conflict and Aligned differ in whether the tenths point in the same direction as the whole digits. In Tenths the whole digits match.",
        "",
        "| File | Set | Invalid | Verdict | Citation | Both |",
        "|---|---|---:|---:|---:|---:|",
        *details,
        "",
    ]
    if changes:
        lines.extend(
            [
                "Changes refer to each original file.",
                "",
                "| File | Unit | Correct | Gained | Lost |",
                "|---|---|---:|---:|---:|",
                *changes,
                "",
                "The same student weights run twice with opposite request orders. Times exclude loading.",
                "",
                "| File | Order | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
                "|---|---|---:|---:|---:|---:|---:|",
                *costs,
                "",
            ]
        )
    if losses:
        lines.extend(
            [
                "Missed counts successes lost against each teacher budget.",
                "",
                "| File | Unit | Budget | Teacher | Missed |",
                "|---|---|---:|---:|---:|",
                *losses,
                "",
            ]
        )
    return lines
