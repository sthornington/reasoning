"""Compare joint decisions with a fixed ranking and verify deployed behavior."""

import rule_joint_replay as replay
import rule_joint_trial as trial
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
        lines.extend(behavior(files))
        lines.extend(isolated(files))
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
