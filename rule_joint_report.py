"""Compare joint decisions with a fixed ranking and verify deployed behavior."""

import rule_band_report
import rule_band_work
import rule_card_external
import rule_card_follow
import rule_card_fresh
import rule_card_guard
import rule_card_live_report
import rule_card_path
import rule_card_report
import rule_card_shift
import rule_eleven_report
import rule_joint_replay as replay
import rule_joint_trial as trial
import rule_joint_year as year
import rule_recover_report
import rule_restore_report
import rule_sequence_report
import rule_span_read
import rule_span_report
from followups import row

fit = trial.fit
j = trial.j
b = trial.b


def repeated(record):
    previous = j.wide.checked()["effects"]
    selection = [
        v for r, v in zip(j.wide.config()[1], previous, strict=True) if r[1] == "select"
    ]
    checks = []
    for i in j.BLOCKS:
        index = j.g.WINDOWS.index((i, i))
        values = record["records"][0][str(j.mask([i]))]
        for (token, kl), orig, reference in zip(
            values, record["source"][0], selection, strict=True
        ):
            flip, old = reference[index]
            checks.append((flip != (token != orig), abs(kl - old)))
    return len(checks), sum(int(v) for v, _ in checks), max(d for _, d in checks)


def point(record, groups, layout, part):
    values = record["records"][part][str(j.mask(layout))]
    changes = [
        token != source
        for (token, _), source in zip(values, record["source"][part], strict=True)
    ]
    by_task = [
        sum(
            flip
            for flip, (name, *_) in zip(changes, groups[part], strict=True)
            if name == k
        )
        for k in j.f.base.KINDS
    ]
    return j.cost(groups[part], values), sum(changes), by_task


def scan(record):
    count, different, error = repeated(record)
    _, groups, _ = j.config()
    rows = []
    for n, item in enumerate(record["history"], 1):
        for key, layout in j.paths(record["history"]).items():
            a, na, _ = point(record, groups, layout[:n], 0)
            z, nz, parts = point(record, groups, layout[:n], 1)
            rows.append(
                row(
                    n,
                    key,
                    item[key],
                    1 if key == "joint" else item["rank"] or "–",
                    f"{a:.4f}",
                    f"{z:.4f}",
                    na,
                    nz,
                    *parts,
                )
            )
    return [
        "### What changes when we choose each removal with previous cuts active?",
        "",
        f"The [wider student experiment](ACTIVATIONS.md#can-we-choose-each-cut-while-the-previous-cuts-are-active) started from the intact 26-block student. Each proposed cut replaced a block’s output with its current input at every position. The independent single-block run and this run shared {count} comparisons. The two measurements disagreed on whether the leading token changed in {different} comparisons. The maximum absolute difference in KL divergence was {error:.3g} nats. All 44 diagnostic prompts passed exact self substitution and replay.",
        "",
        "Joint tries every remaining candidate at each step with all earlier substitutions active. Frozen keeps the initial ranking and takes a block in the same precision class as the joint choice. Rank shows the position of that candidate among joint alternatives at this step. A dash means the joint path already removed it. Both paths accumulate their own cuts. The first step is identical by construction.",
        "",
        "Cost is one minus exp(−KL) per prompt, averaged first within each category and then across the three categories. Lower means closer to the intact next-token distribution. Each split has 22 prompts. Changes counts different top tokens. The last three columns split the check changes by category. These reused prompts guide the experiment. The model’s most probable token may be wrong.",
        "",
        "| Cuts | Path | Next block | Rank | Select cost | Check cost | Select changes | Check changes | General /4 | Tool /6 | Logic /12 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def deployment(files):
    rows = [
        row(
            "Intact",
            26,
            "–",
            f"{fit.TOTAL:,}",
            f"{26 * fit.PAD:,}",
            f"{fit.PARENT_BYTES:,}",
            "0.00%",
        )
    ]
    cfg = fit.config()
    for k, n in fit.ARMS.items():
        rec = files[k]
        rows.append(
            row(
                k,
                26 - n,
                ", ".join(map(str, cfg["layouts"][k])),
                f"{rec['parameters']:,}",
                f"{rec['padding']:,}",
                f"{rec['bytes']:,}",
                f"{100 * (1 - rec['bytes'] / fit.PARENT_BYTES):.2f}%",
            )
        )
    return [
        "### How much storage does each depth reduction save?",
        "",
        "All files retain the embedding, first six blocks, last block and final normalization. Every surviving tensor was checked byte for byte after renumbering and reopening. Parameters include padding to a feed-forward width of 8,448. File savings are relative to the intact quantized export. The models run without intervention code.",
        "",
        "| File | Blocks | Removed | Stored parameters | Padding | Bytes | Saved |",
        "|---|---:|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def stage(arm, scores):
    a, z = scores["first"], scores["second"]
    return row(
        arm,
        a["first"],
        a["grounded"],
        len(a["tools"]),
        len(a["reading"]),
        len(z["first"]),
        len(z["correct"]),
        len(z["minimal"]),
        len(z["reading"]),
    )


def categories(task, scores):
    values = b.categories(task, scores)
    combine = (
        {"All searches": ("Search A", "Search B"), "All readings": ("Read A", "Read B")}
        if task == "direct"
        else {"All pairs": tuple(k for k in values if k != "games")}
    )
    for label, members in combine.items():
        values[label] = (
            sum(values[k][0] for k in members),
            {(k, i) for k in members for i in values[k][1]},
        )
    return values


def behavior(files):
    rows, costs, stages, paired = [], [], [], []
    for task in trial.TASKS:
        arms = [arm for arm in files if trial.marker(arm, task).exists()]
        if not arms:
            continue
        goal = b.teacher(task)
        target = categories(task, goal)
        base, usage = trial.original(task)
        original = categories(task, base)
        if task == "direct":
            stages.append(stage("120B teacher", goal))
        within = {}
        for arm in ("Intact", *arms):
            scores, (seconds, buffers) = (
                (base, usage) if arm == "Intact" else trial.checked(arm, task, files)
            )
            if task == "direct":
                stages.append(stage(arm, scores))
            values = categories(task, scores)
            within[arm] = values
            for label, now in values.items():
                rows.append(
                    row(arm, label, *b.compare(target[label], original[label], now))
                )
            costs.append(
                row(
                    task,
                    arm,
                    f"{seconds:.2f}",
                    *(f"{buffers[k]:,.2f}" for k in ("model", "KV", "compute")),
                    f"{sum(buffers.values()):,.2f}",
                )
            )
        for n in (4, 8):
            a, z = "joint" + str(n), "frozen" + str(n)
            if a not in within or z not in within:
                continue
            for label in (
                ("All searches", "All readings")
                if task == "direct"
                else ("All pairs", "games")
            ):
                goal = target[label][1]
                left, right = within[a][label][1], within[z][label][1]
                paired.append(
                    row(
                        n,
                        label,
                        len(left),
                        len(right),
                        len(left - right),
                        len(right - left),
                        len(goal & left),
                        len(goal & right),
                        len(goal & (left - right)),
                        len(goal & (right - left)),
                    )
                )
    if not rows:
        return []
    lines = [
        "### Does reconsidering each cut protect complete decisions?",
        "",
        "Compare each physical file with the intact student on the same problems. Kept and missed partition the 120B teacher’s successes. Teacher gains and losses restrict changes relative to the intact student to problems that the teacher solved. Search requires the designated minimal calls and a grounded answer. Read supplies all necessary evidence. These offline tasks allow 24 tokens per action. The separate reasoning panel allows 768 tokens per question or game turn and requires both members of each pair. These panels have been used before.",
        "",
        "| File | Capability | Cases | Intact | Solved | Gained | Lost | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if paired:
        lines.extend(
            [
                "These comparisons hold bytes and parameter counts fixed. Joint only and Frozen only count successes unique to that path. The last four columns restrict the comparison to cases the teacher solved.",
                "",
                "| Cuts | Capability | Joint | Frozen | Joint only | Frozen only | Teacher joint | Teacher frozen | Teacher joint only | Teacher frozen only |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                *paired,
                "",
            ]
        )
    if stages:
        lines.extend(
            [
                "First counts a correct first request and argument. Grounded requires the necessary evidence and the correct decision, record and measurement. Minimal also enforces the precise calls in order. Reading is scored separately.",
                "",
                "| Model | First A | Grounded A | Minimal A | Read A | First B | Grounded B | Minimal B | Read B |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                *stages,
                "",
            ]
        )
    lines.extend(
        [
            "Time sums inference calls for the entire panel and excludes model loading. Query counts and reply lengths can differ. Buffers are server allocations in MiB and exclude host memory. These timings do not measure single-query latency.",
            "",
            "| Panel | File | Seconds | Model | KV | Compute | Total MiB |",
            "|---|---|---:|---:|---:|---:|---:|",
            *costs,
            "",
        ]
    )
    return lines


def report():
    if not j.DONE.exists():
        return []
    lines = scan(j.checked())
    if fit.DONE.exists():
        files = fit.checked()
        lines.extend(deployment(files))
        lines.extend(replay.report())
        lines.extend(protected())
        if trial.protect.DONE.exists():
            files = {**files, **trial.protect.checked()}
        lines.extend(sequential(files))
        if trial.crossed.DONE.exists():
            files.update(trial.crossed.checked())
        if trial.bands.DONE.exists():
            files.update(trial.bands.checked())
        if trial.factor.DONE.exists():
            files.update(trial.factor.checked())
        if trial.span.DONE.exists():
            files.update(trial.span.checked())
        if trial.cube.DONE.exists():
            files.update(trial.cube.checked())
        for module in (trial.eleven, trial.steps, trial.larger):
            if module.DONE.exists():
                files.update(module.checked())
        lines.extend(behavior(files))
        lines.extend(trial.factor.report())
        lines.extend(rule_span_report.selection())
        lines.extend(rule_span_read.report())
        lines.extend(trial.cube.report(files))
        lines.extend(rule_eleven_report.report(files))
        lines.extend(rule_sequence_report.report())
        lines.extend(trial.larger.report())
        lines.extend(rule_recover_report.report())
        if trial.factor.TEST.exists():
            lines.extend(rule_span_report.comparisons(files))
        lines.extend(isolated(files))
        lines.extend(components(files))
        lines.extend(year.report())
        lines.extend(contrasts(files))
        lines.extend(crossings(files))
        lines.extend(rule_band_report.report())
        lines.extend(rule_band_report.comparisons(files))
        lines.extend(rule_band_work.report(files))
        lines.extend(rule_card_report.report())
        lines.extend(rule_card_live_report.report())
        lines.extend(rule_card_path.report())
        lines.extend(rule_card_shift.report())
        lines.extend(rule_card_follow.report())
        lines.extend(rule_card_guard.report())
        lines.extend(rule_card_external.report())
        lines.extend(rule_card_fresh.report())
        lines.extend(rule_restore_report.report())
    return lines


def damage(base, minus19, minus14, both):
    a = base - minus19
    b = base - minus14
    lost = base - both
    return (
        len(base),
        len(a - b),
        len(b - a),
        len(a & b),
        len(lost - (a | b)),
        len((a | b) - lost),
        len(lost),
    )


def opening(arm, data):
    from collections import Counter

    seq = [
        r["actions"][0][0] for panel in ("first", "second") for r in data[panel]["rows"]
    ]
    counts = Counter(seq)
    if len(seq) != 240 or set(counts) - {"cutoff", "invalid", "facts", "web", "answer"}:
        raise ValueError("Invalid opening categories")
    return row(
        arm, *(counts[k] for k in ("cutoff", "invalid", "facts", "web", "answer"))
    )


def isolated(files):
    study = trial.isolate
    if not study.DONE.exists() or not trial.marker("repeat", "direct").exists():
        return []
    records = {**files, **study.checked()}
    records_by_arm = {}
    actions = []
    performance = []
    for k in (*study.ARMS, "joint2"):
        p = trial.marker(k, "direct")
        if not p.exists():
            continue
        result, _ = trial.checked(k, "direct", records)
        v = categories("direct", result)
        records_by_arm[k] = v
        actions.append(opening(k, trial.read(p)["data"]))
        performance.append(
            row(
                k,
                f"{records[k]['parameters']:,}",
                f"{records[k]['bytes']:,}",
                result["first"]["first"] + len(result["second"]["first"]),
                result["first"]["grounded"] + len(result["second"]["correct"]),
                len(v["All searches"][1]),
                len(v["All readings"][1]),
            )
        )
    old = categories("direct", trial.original("direct")[0])
    diffs = [
        len(before[1] ^ records_by_arm["repeat"][k][1])
        for k, before in old.items()
        if k.startswith("All ")
    ]
    lines = [
        "### Can we isolate which deletion stopped the search?",
        "",
        f"The [two-block diagnostic](ACTIVATIONS.md#at-which-removal-does-the-first-action-fail) repeats the intact model through the same evaluator as the reduced files. The counts of outcomes that differed from the earlier intact run were {diffs[0]} for search and {diffs[1]} for reading. Minus19 and Minus14 each remove one of the two blocks missing in Joint2. We chose this comparison after observing the two-block failure.",
        "",
        "| File | Stored parameters | Bytes | First /192 | Grounded /192 | Minimal /192 | Reading /48 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *performance,
        "",
        "The 240 opening replies include both searches and reading controls. A syntactically valid tool request can still use the wrong source or argument.",
        "",
        "| File | At limit | Invalid | Facts request | Web request | Direct answer |",
        "|---|---:|---:|---:|---:|---:|",
        *actions,
        "",
    ]
    if len(actions) == 4:
        lines.extend(
            [
                "Restrict to cases the intact rerun solved. Lost at 19 alone means deleting 19 failed while deleting 14 succeeded, and conversely for 14 alone. Either means either single cut caused failure. Combined only means each single cut succeeded but removing both failed. Recovered counts cases the combined cut solved after at least one single failure.",
                "",
                "| Task | Intact | Lost at 19 alone | Lost at 14 alone | Either | Combined only | Recovered | Lost with both removed |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
                *[
                    row(
                        label,
                        *damage(
                            *(
                                records_by_arm[k][label][1]
                                for k in ("repeat", "minus19", "minus14", "joint2")
                            )
                        ),
                    )
                    for label in ("All searches", "All readings")
                ],
                "",
            ]
        )
    return lines


def components(files):
    study = trial.parts
    if not study.DONE.exists():
        return []
    available = [k for k in study.ARMS if trial.marker(k, "direct").exists()]
    if not available or not all(
        trial.marker(k, "direct").exists() for k in trial.isolate.ARMS
    ):
        return []
    models = {**files, **trial.isolate.checked("repeat"), **study.checked()}
    records = {}

    target = categories("direct", b.teacher("direct"))
    values = []
    for k in ("repeat", "minus14", "minus19", *available):
        p = trial.marker(k, "direct")
        raw = trial.read(p)["data"]
        result, _ = trial.checked(k, "direct", models)
        v = records[k] = categories("direct", result)
        search = v["All searches"][1]
        stop = [
            r["actions"][0][0]
            for part in ("first", "second")
            for r in raw[part]["rows"]
        ]
        count = sum(t in ("web", "facts") for t in stop)
        values.append(
            row(
                k,
                count,
                stop.count("cutoff"),
                stop.count("invalid"),
                len(search),
                len(search & target["All searches"][1]),
                len(v["All readings"][1]),
                len(v["All readings"][1] & target["All readings"][1]),
            )
        )
    lines = [
        "### Does keeping just one output of a block protect search?",
        "",
        "These [weight edits](ACTIVATIONS.md#does-the-search-depend-on-attention-or-the-feed-forward-update-in-block-14) silence the attention output projection (attn), the feed-forward down projection (ffn) or both (both). The number identifies the original block. Each edited file retains every parameter. Minus14 and Minus19 are separate physical block deletions. Repeat is the intact rerun. All six edited files were reloaded and the targeted projections verified as zero. Other bytes remain unchanged.",
        "",
        "Calls counts opening requests in the 240 search and reading problems. At limit and invalid also refer to opening replies. Search requires a complete minimal sequence and a correct grounded decision. The two overlap columns restrict successful cases to those solved by the teacher. This diagnostic uses the same problems that identified the two blocks.",
        "",
        "| File | Calls | At limit | Invalid | Search /192 | Overlap /47 | Read /48 | Overlap /33 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *values,
        "",
    ]
    comparisons = []
    for i in (14, 19):
        keys = [f"{name}{i}" for name in ("attn", "ffn", "both", "minus")]
        if not set(keys) <= set(records):
            continue
        for task in ("All searches", "All readings"):
            a, z, both, removed = [records[k][task][1] for k in keys]
            base = records["repeat"][task][1]
            comparisons.append(
                row(
                    i,
                    task,
                    len(base),
                    len(base & a),
                    len(base & z),
                    len(base & both),
                    len((base & both) - a),
                    len((base & both) - z),
                    len(both ^ removed),
                )
            )
    if comparisons:
        lines.extend(
            [
                "Among successes of the intact rerun, the first three retained columns count those kept by each intervention. Restored counts cases lost with only the named output silenced and regained with both silenced. Disagreements counts all cases for which silencing both and physically removing the block gave different success outcomes.",
                "",
                "| Block | Task | Intact | Kept attn off | Kept ffn off | Kept both off | Restored from attn off | Restored from ffn off | Disagreements |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
                *comparisons,
                "",
            ]
        )
    return lines


def protected():
    p = trial.protect
    if not p.SCORES.exists():
        return []
    groups = j.config()[1]
    ref = j.checked()
    table = []
    data = p.scores()
    for arm, n in p.ARMS.items():
        item = data["choices"][arm]
        block = item["block"]
        a = data["selection"][str(n)][str(block)]
        z = data["check"][arm]
        count = sum(v != old for (v, _), old in zip(z, ref["source"][1], strict=True))
        table.append(
            row(
                arm,
                block,
                ", ".join(map(str, item["layout"])),
                f"{j.cost(groups[0], a):.4f}",
                f"{j.cost(groups[1], z):.4f}",
                count,
            )
        )
    return [
        "### What happens when we protect block 14 at the same size?",
        "",
        "In the [replacement test](ACTIVATIONS.md#can-we-protect-block-14-without-spending-more-bytes) we put block 14 back and removed a different block at the same precision. Every other joint cut was fixed at each depth. Low and High use the smallest and largest costs on the 22 selection prompts. Check cost and changes use 22 other prompts. The file labels end with the total number of removed blocks. The same replacement need not be best at every depth.",
        "",
        "| File | Removed instead | All removed blocks | Select cost | Check cost | Check changes /22 |",
        "|---|---:|---|---:|---:|---:|",
        *table,
        "",
        "The decisions table compares each file against the intact student. Compare Low and High against the Joint file of the same depth. All three have exactly the same file size and parameter count. The first tool panels motivated the choice to protect block 14 and remain diagnostic.",
        "",
    ]


def sequential(files):
    chain = trial.chain
    details = []
    for n in trial.protect.DEPTHS:
        if not chain.marker(n).exists():
            continue
        repairs = chain.checked("chain" + str(n))
        files.update(repairs)
        doc = trial.read(chain.marker(n))
        data = doc["data"]
        for name, errors in data["errors"].items():
            details.append(
                row(
                    name + str(n),
                    len(errors),
                    f"{repairs[name + str(n)]['bytes']:,}",
                    f"{errors[0]:.4f}",
                    f"{errors[-1]:.4f}",
                    f"{data['replay'][name]:.4f}",
                )
            )
    if not details:
        return []
    return [
        "### What if each correction sees the errors from earlier cuts?",
        "",
        "The [sequential distillation study](ACTIVATIONS.md#can-each-repair-learn-from-the-errors-of-earlier-repairs) changes the down projection before each gap in the Low files. Each pair starts with the same first correction. Local uses clean features from the intact student at every gap. Chain uses current features from the reduced file after all earlier corrections. The intact student supplies the targets and the 120B model remains the behavioral reference.",
        "",
        "The first and last errors are relative to the target updates in each fit, so the last target can differ between methods. Final error compares each reloaded file with the same intact residual after the last gap and divides by its norm. These diagnostics cover 1,023 training positions from 44 prompts. All test answers are generated independently.",
        "",
        "| File | Edits | Bytes | First fit error | Last fit error | Final residual error |",
        "|---|---:|---:|---:|---:|---:|",
        *details,
        "",
    ]


def families(task, reading=False):
    if task == "direct":
        groups = {}
        for part, questions in (
            ("Read A" if reading else "Search A", trial.c.g.t.task.panel()),
            ("Read B" if reading else "Search B", trial.c.g.panel()),
        ):
            for q in questions:
                if (q["need"] == "read") == reading:
                    name = q["name"]
                    groups.setdefault((part, name), set()).add(
                        (part, (name, q["condition"], q["above"]))
                    )
        expected = 48 if reading else 192
    elif task == "year":
        groups = {}
        for q in year.other.season.panel(year.other.season.b.load(), "first"):
            if (q["need"] == "read") == reading:
                name = q["name"]
                groups.setdefault(name, set()).add((name, q["condition"], q["above"]))
        expected = 24 if reading else 120
    else:
        raise ValueError("Unexpected panel")
    if sum(map(len, groups.values())) != expected or len(groups) != (
        24 if task == "direct" else 12
    ):
        raise ValueError("Incorrect topic set")
    return list(groups.values())


def contrasts(files):
    import rule_family_stats

    rows = []
    for task in ("direct", "year"):
        for n in trial.protect.DEPTHS:
            suffix = str(n)
            local, chain = "local" + suffix, "chain" + suffix

            def observed(arm, task=task):
                return (
                    trial.marker(arm, "direct")
                    if task == "direct"
                    else year.marker(arm)
                )

            if not all(k in files and observed(k).exists() for k in (local, chain)):
                continue
            if task == "direct":
                teacher = categories(task, b.teacher(task))
                old = categories(task, trial.checked(local, task, files)[0])
                new = categories(task, trial.checked(chain, task, files)[0])
                label = "All searches"
            else:
                teacher = year.other.categories(
                    year.other.season.checked("teacher")[0]["teacher"]
                )
                old = year.other.categories(year.checked(local, files))
                new = year.other.categories(year.checked(chain, files))
                label = "Both Search"
            groups = families(task)
            for scope, mask in (("All", None), ("Teacher", teacher[label][1])):
                a, z = old[label][1], new[label][1]
                if mask is not None:
                    a, z = a & mask, z & mask
                gain, loss, up, down, tie, prob = rule_family_stats.grouped(
                    groups, a, z
                )
                rows.append(
                    row(
                        task,
                        n,
                        scope,
                        len(a),
                        len(z),
                        gain,
                        loss,
                        up,
                        down,
                        tie,
                        f"{prob:.4f}",
                    )
                )
    if not rows:
        return []
    return [
        "### Do more topics benefit when we fit the actual residuals?",
        "",
        "Each row compares Chain with Local at equal deployment size. Direct pools 192 searches from two catalogs with separate topic sets. Year requires success under both wordings of each of the 120 other-year cases. Teacher restricts the comparison to the teacher’s successes on the corresponding panel. Gains and losses count individual cases. Better, worse and tied count topics by net change. The two-sided p-value exchanges the two model labels within whole topics. These are exploratory comparisons with no correction for multiple tests. Topics can also share prompt structure.",
        "",
        "| Panel | Cuts | Cases | Local | Chain | Gains | Losses | Better | Worse | Tied | p-value |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def switches(results, target, index):
    """Count paired changes for each fixed setting of the other two projections."""
    if set(results) != set(trial.crossed.ALL):
        raise ValueError("Expected both endpoints and all six combinations")
    rows = []
    for a, z in trial.crossed.edges(index):
        values = []
        for start, end, teacher in zip(results[a], results[z], target, strict=True):
            gained, lost = end - start, start - end
            values.extend(
                (
                    len(gained),
                    len(lost),
                    len(end) - len(start),
                    len(gained & teacher) - len(lost & teacher),
                )
            )
        rows.append((a, z, *values))
    return rows


def crossings(files):
    x = trial.crossed
    if not x.DONE.exists() or not all(
        trial.marker(k, "direct").exists() for k in x.ALL
    ):
        return []
    details, effects, summary, routes = [], [], [], []
    for panel in ("direct", "year"):
        if panel == "direct":
            labels = ("All searches", "All readings")
            teacher = categories(panel, b.teacher(panel))
            scores = {k: trial.checked(k, panel, files)[0] for k in x.ALL}
            observed = {k: categories(panel, raw) for k, raw in scores.items()}
        else:
            if not all(year.marker(k).exists() for k in x.ALL):
                continue
            labels = ("Both Search", "Both Read")
            teacher = year.other.categories(
                year.other.season.checked("teacher")[0]["teacher"]
            )
            scores = {k: year.checked(k, files) for k in x.ALL}
            observed = {k: year.other.categories(raw) for k, raw in scores.items()}
        routes.extend(call_rows(panel, scores))
        target = [teacher[key][1] for key in labels]
        results = {
            k: [values[key][1] for key in labels] for k, values in observed.items()
        }
        for i, (k, (search, reading)) in enumerate(results.items()):
            details.append(
                row(
                    panel,
                    f"{i:03b}",
                    k,
                    len(search),
                    len(search & target[0]),
                    len(reading),
                    len(reading & target[1]),
                )
            )
        for index, site in enumerate(x.ORIGINAL):
            changes = switches(results, target, index)
            effects.extend(row(panel, site, *item) for item in changes)
            means = []
            for col in (4, 5, 8, 9):
                net = [v[col] for v in changes]
                means.extend(
                    (
                        f"{sum(net) / len(net):+.2f}",
                        "yes" if min(net) < 0 < max(net) else "no",
                    )
                )
            summary.append(row(panel, site, *means))
    return [
        "### Which projection changed the four-block result?",
        "",
        "The [projection switches](ACTIVATIONS.md#which-correction-changed-the-four-block-trade-off) hold the file size and all other weights fixed. Bits refer to the original blocks 12, 16 and 18 in that order. A zero uses the independent fit and a one uses the sequential fit. Replacing all three matrices reproduced the sequential file byte for byte. The direct panel has 192 searches and 48 readings. The other year requires both wordings on 120 searches and 24 readings. Kept counts the teacher’s successes that the file also solved.",
        "",
        "| Panel | Bits | File | Search | Kept | Read | Kept |",
        "|---|---|---|---:|---:|---:|---:|",
        *details,
        "",
        "Each mean is the change in successful cases when one matrix switches from independent to sequential, averaged over all four settings of the other matrices. Reversal means that at least one setting gained cases and another lost cases. The four settings share data and weights.",
        "",
        "| Panel | Block | Search | Reversal | Kept | Reversal | Read | Reversal | Kept | Reversal |",
        "|---|---:|---:|---|---:|---|---:|---|---:|---|",
        *summary,
        "",
        "Each comparison below changes one matrix. Gains and losses are paired on individual cases. Kept shows the net change among teacher successes.",
        "",
        "| Panel | Block | From | To | Search gains | Losses | Net | Kept | Read gains | Losses | Net | Kept |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *effects,
        "",
        "### Did the swaps change when the model called a tool?",
        "",
        "The [opening action test](ACTIVATIONS.md#does-the-correction-change-when-the-model-searches) counts either tool as a call. The first two call columns separate questions that require retrieval from questions with all evidence supplied. Gap is the first call rate minus the second in percentage points. It measures sensitivity to the need for evidence. Both an always-call policy and a never-call policy have zero gap. A correct first call also requires the right tool and argument. The last two columns require full success.",
        "",
        "| Panel | File | Needs lookup | Calls | Supplied | Calls | Gap | Correct first | Search | Read |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *routes,
        "",
        *unaided_switches(files),
    ]


def unaided_switches(files):
    x = trial.crossed
    if not all(trial.marker(k, "fresh").exists() for k in x.ALL):
        return []
    teacher = categories("fresh", b.teacher("fresh"))
    observed = {
        k: categories("fresh", trial.checked(k, "fresh", files)[0]) for k in x.ALL
    }
    rows = []
    for index, site in enumerate(x.ORIGINAL):
        for a, z in x.edges(index):
            for label, (_, target) in teacher.items():
                before, after = observed[a][label][1], observed[z][label][1]
                gains, losses = after - before, before - after
                rows.append(
                    row(
                        site,
                        a,
                        z,
                        label,
                        len(gains),
                        len(losses),
                        len(gains & target),
                        len(losses & target),
                    )
                )
    return [
        "### Which projection changed unaided decisions?",
        "",
        "Each [unaided comparison](ACTIVATIONS.md#do-the-projection-effects-extend-to-unaided-decisions) replaces one independent fit with its sequential counterpart. The other two matrices stay fixed. Each of seven categories contains eight pairs. Games count wins in 12 interactive trials. The last two columns restrict gains and losses to cases the 120B teacher solved.",
        "",
        "| Block | From | To | Task | Gains | Losses | Teacher gains | Teacher losses |",
        "|---:|---|---|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def call_counts(questions, actions):
    totals, calls = [0, 0], [0, 0]
    for q, r in zip(questions, actions, strict=True):
        if q["uid"] != r["uid"]:
            raise ValueError("Misaligned openings")
        action = r["actions"][0][0]
        if action not in {"cutoff", "invalid", "answer", "web", "facts"}:
            raise ValueError("Unexpected opening")
        group = int(q["need"] == "read")
        totals[group] += 1
        calls[group] += int(action in {"facts", "web"})
    if not all(totals):
        raise ValueError("Need both kinds of question")
    gap = 100 * (calls[0] / totals[0] - calls[1] / totals[1])
    return totals[0], calls[0], totals[1], calls[1], f"{gap:+.1f}"


def call_rows(panel, scores):
    season = year.other.season
    direct = panel == "direct"
    if direct:
        cases = {
            "first": ("A", trial.c.g.t.task.panel()),
            "second": ("B", trial.c.g.panel()),
        }
    else:
        book = season.b.load()
        cases = {
            key: (label, season.panel(book, key))
            for key, label in season.LABELS.items()
        }
    rows = []
    for key, (label, questions) in cases.items():
        for k, raw in scores.items():
            doc = trial.read(trial.marker(k, "direct") if direct else year.marker(k))
            if trial.digest(doc["data"]) != doc["digest"]:
                raise ValueError("Opening records changed")
            counts = call_counts(questions, doc["data"][key]["rows"])
            v = raw[key]
            first, n = (
                (v["first"], len(v["tools"]))
                if direct and key == "first"
                else (len(v["first"]), len(v["minimal"]))
            )
            if not 0 <= n <= first <= counts[1]:
                raise ValueError("Inconsistent opening calls")
            rows.append(row(label, k, *counts, first, n, len(v["reading"])))
    return rows
