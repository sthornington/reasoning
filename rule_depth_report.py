"""Aggregate activation fit, independent behavior and deployment costs after depth reduction."""

import rule_depth_trial as trial
import rule_time_gate_report as scores
from followups import row

fit = trial.fit


def diagnostic(data):
    start = data["start"]
    size = data["files"]["cut"]["bytes"]
    rows = []
    for i in fit.t.STARTS:
        record = data["metrics"][str(i)]
        for arm in ("repack", "repair", "reverse"):
            ratios = record[arm]
            means = [sum(ratios[k].values()) / 3 for k in fit.SPLITS]
            rows.append(
                row(
                    f"{i + 1}–{i + 10}",
                    arm,
                    *(
                        f"{x:.4f}"
                        for x in (*means, *(ratios["check"][k] for k in fit.KINDS))
                    ),
                )
            )
    return [
        "### Can one down projection replace ten blocks?",
        "",
        f"The [activation study](ACTIVATIONS.md#can-one-down-projection-carry-ten-missing-blocks) selected blocks {start + 1} through {start + 10} for removal, counting from zero. All four reloaded files have 16 blocks and {fit.PARAMETERS:,} parameters, down {100 * (1 - fit.PARAMETERS / 2386197504):.1f}% from 2,386,197,504. They each occupy {size:,} bytes, down {100 * (1 - size / 1413442464):.1f}% from 1,413,442,464. The embedding and the final block keep their original tensor bytes. The repair changes one surviving down projection. The optional clue adapter adds 159,844 bytes plus two scalar bounds to any of these files.",
        "",
        "The target is the update made by the missing blocks in the 26-block student. The teacher selected successful training pairs. The student supplied all activations. The fit used 44 prompts, the cut choice used 22 and the diagnostic check used another 22. Each number compares the remaining error at output positions with the size of the missing update. Plain removal gives 1. Lower is better. The first three columns average the three categories equally. Only the selection score of the positive repair chose the gap. These measurements use recorded inputs to the projection and do not measure subsequent reasoning.",
        "",
        "| Removed | Weight change | Fit | Selection | Check | General check | Tool check | Logic check |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def immediate_sets(flags):
    groups = trial.r.b.TEST
    result = {}
    for suffix, kind in (("", "Brief"), (" extended", "Extended")):
        result[kind] = (
            72 * len(groups),
            {(p, i) for p in groups for i in scores.PAIRS(flags[p + suffix])},
        )
    for k in trial.r.test.trial.GUARDS:
        result[k] = (len(flags[k]), scores.correct(flags[k]))
    return result


def compare(arm, mode, base, now, teachers):
    if set(base) != set(now):
        raise ValueError("Incomplete comparison")
    rows = []
    for label, (n, hits) in now.items():
        total, prior = base[label]
        teacher = teachers.get(label)
        if total != n or (teacher is not None and teacher[0] != n):
            raise ValueError("Unmatched tasks")
        rows.append(
            row(
                arm,
                mode,
                label,
                n,
                *scores.comparison(
                    prior, hits, None if teacher is None else teacher[1]
                ),
            )
        )
    return rows


def short(files, arms):
    before = trial.e.checked()
    panels = trial.r.b.TEST
    known = {
        (p, i) for p, m in panels.items() for i in trial.r.transfer.reference(p, m, 768)
    }
    teacher = {"Extended": (72 * len(panels), known)}
    rows = []
    for arm in arms:
        data = trial.checked(arm, "short", files)
        for mode in ("base", "conditional"):
            baseline = immediate_sets(before["scores"][mode])
            now = immediate_sets(data["scores"][mode])
            rows.extend(compare(arm, mode, baseline, now, teacher))
    return rows


def external(task, files, arms):
    b = trial.broad
    mode = "direct" if task == "tools" else task
    target = b.g.categories(mode, b.g.teacher(mode))
    if task == "tools":
        wins, doc = b.trial.checked("project", task)
        base = b.g.categories(mode, wins)
        cost = (
            sum(doc[k]["seconds"] for k in ("first", "second")),
            sum(doc["buffers"].values()),
        )
    else:
        base, cost = b.checked("project", task)
    rows, costs = [], []
    for arm in ("project", *arms):
        now, (seconds, mib) = (
            (base, cost) if arm == "project" else trial.checked(arm, task, files)
        )
        rows.extend(compare(arm, task, base, now, target))
        costs.append(row(task, arm, f"{seconds:.3f}", f"{mib:,.2f}"))
    return rows, costs


@trial.r.trial.mix.source_snapshot()
def report():
    if not fit.DONE.exists():
        return []
    data = fit.checked()
    files = data["files"]
    lines = diagnostic(data)
    rows, costs = [], []
    for task in trial.TASKS:
        arms = [k for k in fit.ARMS if trial.marker(k, task).exists()]
        if not arms:
            continue
        if task == "short":
            rows.extend(short(files, arms))
        else:
            values, resources = external(task, files, arms)
            rows.extend(values)
            costs.extend(resources)
    if rows:
        lines.extend(
            [
                "### Which decisions survive the ten-block cut?",
                "",
                "Cut removes the blocks. Repack also requantizes the preceding down projection. Repair adds the predicted update before quantization and reverse subtracts it. Compare each file to the original Project student in the same mode. Base and conditional use a 24-token answer limit without and with the conditional clue signal. Brief and Extended require both members of each logic pair. Teacher overlap there refers to the 768-token teacher on the extended instruction. Tools and fresh run the standalone files without that signal. They measure complete searches and reading, and separate unaided problems and games. Each row counts successes gained and lost individually. Teacher gains and losses restrict those changes to problems the teacher solved.",
                "",
                "| File | Mode | Test | Cases | Original | Solved | Gained | Lost | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
            ]
        )
    if costs:
        lines.extend(
            [
                "Execution time sums measured inference calls across a whole panel. The models can make different numbers of calls or generate different answer lengths. GPU buffers include the weights, cache and compute storage. These figures exclude host memory and file loading.",
                "",
                "| Panel | File | Inference seconds | GPU MiB |",
                "|---|---|---:|---:|",
                *costs,
                "",
            ]
        )
    return lines
