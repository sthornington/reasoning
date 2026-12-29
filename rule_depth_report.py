"""Aggregate activation fit, independent behavior and deployment costs after depth reduction."""

import rule_depth_trial as trial
import rule_family_stats as family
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


def differences(data):
    rows = []
    for split in fit.SPLITS:
        for arm in trial.pair.COMPARE:
            v = data["metrics"][arm][split]
            rows.append(
                row(
                    split,
                    arm,
                    v["count"],
                    *(f"{v[k]:.4f}" for k in ("whole", "error", "gain", "other")),
                    v["better"],
                )
            )
    return [
        "### Does a small average error hide the effect of a changed rule?",
        "",
        "Each [pair](ACTIVATIONS.md#does-the-down-projection-preserve-the-effect-of-changing-the-rule) has the same clues and two changes to the instruction tokens. The correct answer switches. Repair uses the original regression. Paired adds the differences in both the input and the desired update between the two prompts, scaled by eight. Swapped reverses only the desired difference. Both new files use the same fitting prompts, cut, precision, parameter count and storage as Repair.",
        "",
        "Measure the decoded weight change on the recorded final prompt position. Whole error divides the size of the prediction error by that of the missing update. Difference error takes the difference within each pair first. A zero correction has error one. Gain is the signed projection of the predicted differences onto the actual differences, with one indicating full amplitude in that direction. Other error measures the remaining perpendicular component relative to the actual differences. Improved counts pairs with difference error below one. Fit and selection were used for development. Check uses separate pairs but its original whole error was known.",
        "",
        "| Split | Repair | Pairs | Whole error | Difference error | Gain | Other error | Improved |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def coverage(data):
    out = []
    for arm, (brief, twins) in trial.mix.ARMS.items():
        values = data["errors"][arm]
        out.append(
            row(
                arm,
                "Brief" if brief else "Extended",
                "Changed" if twins else "Repeated",
                *(f"{values[k]:.4f}" for k in fit.KINDS),
            )
        )
    return [
        "### Did fitting both instructions and both decisions help?",
        "",
        "The [coverage test](ACTIVATIONS.md#does-calibration-need-both-instructions-and-both-decisions) keeps the original 44 fitting prompts. It adds twelve new rule pairs drawn from the same teacher-solved training groups, changing only the instruction format between the two logic conditions. The action conditions either repeat all twelve original training sequences or use their matched counterparts. In each matched case the missing observations and first two requests are unchanged, while the final judgment flips. Every variant fits 1,870 positions and changes only the same down projection. Errors below use the original 22 calibration check prompts. Logic check prompts have the extended instruction. Generated replies are evaluated separately.",
        "",
        "| File | Additional rule prompts | Added actions | General error | Action error | Logic error |",
        "|---|---|---|---:|---:|---:|",
        *out,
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
    result["First two extended"] = (
        144,
        {
            (p, i)
            for p in ("Confirmation", "Fourth")
            for i in scores.PAIRS(flags[p + " extended"])
        },
    )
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


def grouped_comparisons(records, known, groups):
    rows = []
    for (arm, mode), now in records.items():
        controls = {
            "repair": ("cut", "repack", "reverse"),
            "paired": ("repair", "swapped"),
            "least": ("most", "cut"),
            "leastfit": ("least", "mostfit", "repair"),
            "mostfit": ("most",),
        }.get(arm, ())
        for other in controls:
            if (other, mode) not in records:
                continue
            base = records[other, mode]
            for label, mask in (("All", None), ("Teacher", known)):
                old, new = (base, now) if mask is None else (base & mask, now & mask)
                g, l, up, down, tie, p = family.grouped(groups, old, new)
                rows.append(
                    row(
                        mode,
                        arm,
                        other,
                        label,
                        len(old),
                        len(new),
                        g,
                        l,
                        up,
                        down,
                        tie,
                        f"{p:.4f}",
                    )
                )
    if not rows:
        return []
    return [
        "### Did the change to the down projection improve complete answers?",
        "",
        "The two earlier panels provide 144 instruction pairs from 24 groups of people. Compare the physical files at the same size. Require two complete correct replies under the extended instruction with a 24-token limit. Each row compares the tested repair to a control, with both files using the indicated adapter policy. Teacher restricts the count to pairs the 120B model solved with up to 768 tokens. Better and worse count groups by net change in solved pairs. The two-sided p-value exchanges the labels of both models within each group. These comparisons reuse evaluation panels and have no adjustment for multiple tests.",
        "",
        "| Policy | Tested | Control | Subset | Control solved | Tested solved | Gained | Lost | Better | Worse | Tied | Grouped p |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def completion(arm, record):
    result = []
    for mode in ("base", "conditional"):
        flags = record["scores"][mode]
        counts = [outcome for values in flags.values() for outcome in values]
        if len(counts) != 1020 or set(counts) - set(trial.r.test.t.e.KINDS):
            raise ValueError("Missing short answers")
        result.append(
            row(
                arm,
                mode,
                *(counts.count(v) for v in ("correct", "wrong", "extra", "timeout")),
                *(f"{record['buffers'][k]:,.2f}" for k in ("model", "KV", "compute")),
                f"{record['seconds']:.2f}",
            )
        )
    return result


def short(files, arms):
    before = trial.e.checked()
    log = trial.e.DONE.with_suffix(".log")
    if log.exists():
        buffers = trial.r.test.d.budgets(
            log.read_text(errors="replace"), trial.r.test.d.t.m.BASE, adapter=False
        )
        completion_rows = completion("project", {**before, "buffers": buffers})
    else:
        completion_rows = []
    panels = trial.r.b.TEST
    known = {
        (p, i) for p, m in panels.items() for i in trial.r.transfer.reference(p, m, 768)
    }
    teacher = {
        "Extended": (72 * len(panels), known),
        "First two extended": (
            144,
            {(p, i) for p, i in known if p in ("Confirmation", "Fourth")},
        ),
    }
    rows = []
    records = {}
    groups = [
        {(p, i) for i in subset}
        for p in ("Confirmation", "Fourth")
        for subset in family.families(panels[p])
    ]
    for arm in arms:
        data = trial.checked(arm, "short", files)
        completion_rows.extend(completion(arm, data))
        for mode in ("base", "conditional"):
            baseline = immediate_sets(before["scores"][mode])
            now = immediate_sets(data["scores"][mode])
            rows.extend(compare(arm, mode, baseline, now, teacher))
            records[arm, mode] = now["First two extended"][1]
    diagnostics = [
        "### Do the shorter files finish their replies?",
        "",
        "Each mode has 1,020 individual prompts with a 24-token answer limit. Extra counts a reply that starts with the expected string but includes more text on a non-tool prompt. At limit counts replies that never emitted a stop token. GPU storage is in MiB for this batch and context. Wall time is for the entire test of a file, including loading, reading the prompts, all intervention modes and rollback. Both rows of each file share the same run. See the searches and games for inference times on standalone files.",
        "",
        "| File | Policy | Correct | Wrong | Extra | At limit | Weights | KV | Compute | Test seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *completion_rows,
        "",
    ]
    return rows, [
        *diagnostics,
        *grouped_comparisons(records, teacher["First two extended"][1], groups),
    ]


def stages(models):
    b = trial.broad

    def values(k, s):
        a = s["first"]
        z = s["second"]
        return row(
            k,
            a["first"],
            a["grounded"],
            len(a["tools"]),
            len(a["reading"]),
            len(z["first"]),
            len(z["correct"]),
            len(z["minimal"]),
            len(z["reading"]),
        )

    rows = [values("120B teacher", b.g.teacher("direct"))]
    for k in ("project", *models):
        path = (
            b.trial.marker(k, "tools") if k == "project" else trial.marker(k, "tools")
        )
        rec = trial.read(path)
        if trial.digest(rec["data"]) != rec["digest"]:
            raise ValueError("Changed tool actions")
        rows.append(values(k, b.c.score(rec["data"], rec["config"])))
    return [
        "### Where does the smaller file lose the search?",
        "",
        "Each model has the same offline evidence tools and 24 tokens per action. Search A has 72 problems and Search B has 120. Each has a separate 24-case reading control with the evidence supplied. First requires the designated initial tool and argument. Grounded requires retrieving the necessary evidence and returning the correct decision, record and measurement. Minimal additionally requires just the specified queries in the specified order. The main comparison above uses Minimal. Read requires a correct direct decision with no queries. Stages are counted independently.",
        "",
        "| Model | First A | Grounded A | Minimal A | Read A | First B | Grounded B | Minimal B | Read B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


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
    if trial.pair.DONE.exists():
        paired = trial.pair.checked()
        files = {**files, **paired["files"]}
        lines.extend(differences(paired))
    if trial.mix.DONE.exists():
        mixed = trial.mix.checked()
        files = {**files, **mixed["files"]}
        lines.extend(coverage(mixed))
    if trial.distributed.gaps.DONE.exists():
        import rule_gaps_report

        fitted = None
        if trial.distributed.DONE.exists():
            fitted = trial.distributed.checked()
            files = {**files, **fitted["files"]}
        lines.extend(rule_gaps_report.report(trial.distributed.config(), fitted))
    rows, costs, comparisons, actions = [], [], [], []
    for task in trial.TASKS:
        arms = [k for k in files if trial.marker(k, task).exists()]
        if not arms:
            continue
        if task == "short":
            values, comparisons = short(files, arms)
            rows.extend(values)
        else:
            values, resources = external(task, files, arms)
            rows.extend(values)
            costs.extend(resources)
            if task == "tools":
                actions = stages(arms)
    if rows:
        lines.extend(
            [
                "### Which decisions survive the ten-block cut?",
                "",
                "Cut removes the blocks. Repack also requantizes the preceding down projection. Repair adds the predicted update before quantization and reverse subtracts it. Compare each file to the original Project student in the same mode. Base and conditional use a 24-token answer limit without and with the conditional clue signal. Brief and Extended require both members of each logic pair. First two extended limits this comparison to Confirmation and Fourth. Teacher overlap there refers to the 768-token teacher on the extended instruction. Tools and fresh run the standalone files without that signal. They measure complete searches and reading, and separate unaided problems and games. Each row counts successes gained and lost individually. Teacher gains and losses restrict those changes to problems the teacher solved.",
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
    lines.extend(actions)
    lines.extend(comparisons)
    lines.extend(patches(files))
    import rule_joint_report

    lines.extend(rule_joint_report.report())
    return lines


def patch_rows(name, group, cases, teacher, file):
    from statistics import mean

    import rule_depth_patch as probe

    keys = [gold for label, rows in cases if label == name for _, gold in rows]
    ref = [i for i, _ in group["source"]]
    rows = []
    for k in probe.methods(name):
        predictions, kl = zip(*group[k], strict=True)
        matched = sum(x == y for x, y in zip(predictions, ref, strict=True))
        if teacher is not None:
            hits = {
                i
                for i, (x, y) in enumerate(zip(predictions, keys, strict=True))
                if x == y
            }
            pairs = {i // 2 for i in hits if i % 2 == 0 and i + 1 in hits}
            if k == "source":
                original = pairs
            stats = (
                len(hits),
                len(pairs),
                len(original - pairs),
                len(pairs - original),
                len(pairs & teacher),
            )
        else:
            stats = ("–",) * 5
        rows.append(row(file, name, k, len(ref), matched, f"{mean(kl):.6f}", *stats))
    return rows


def patches(files):
    import rule_depth_patch as probe

    rows = []
    for k in probe.FILES:
        if k not in files or not probe.marker(k).exists():
            continue
        results, cases = probe.checked(k)
        for name in probe.COUNTS:
            teacher = None
            if name in probe.LOGIC:
                teacher = trial.r.transfer.reference(name, trial.r.b.TEST[name], 768)
            rows.extend(patch_rows(name, results[name], cases, teacher, k))
    if not rows:
        return []
    return [
        "### Does the compressed file need a better prefix or a better final position?",
        "",
        "This [diagnostic replay](ACTIVATIONS.md#is-the-error-at-the-answer-boundary-or-in-the-preceding-context) compares the first token in one prompt at a time. Source uses Project, the original 26-block student. Native uses the smaller file with no patch. For each prompt, copy residual states from Project after block 15 to the smaller file after block 5. Last replaces only the final position. Prefix replaces all earlier positions. Full replaces both and must recover the original top token. Every comparison must reproduce the smaller file’s logits exactly after switching off the intervention.",
        "",
        "For logic pairs, Mean corrects only the average of the two last positions. Contrast corrects only their difference. Other uses the opposite rule’s final state. Matches counts identical first tokens with Project. KL measures mean divergence from Project across the full first-token distribution in nats. Lower is better. Names counts correct first tokens. Pairs requires two correct name tokens. Lost and gained compare with Source. Overlap counts those pairs the 120B teacher solved with full replies at 768 tokens. These are partial decisions. Full answers and completed actions are scored separately.",
        "",
        "| File | Panel | Patch | Prompts | Matches | KL | Names | Pairs | Lost | Gained | Overlap |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
