"""Report intact-student transfer and changes that coincide on the very same tasks."""

import rule_anchor_trial as trial
import rule_recover_trial as smaller
from followups import row
from width_study import read

anchor, holdout = trial.anchor, trial.holdout


def study():
    if not anchor.DONE.exists():
        return []
    adapters = anchor.checked()
    note = []
    if trial.gain.DONE.exists():
        controls = trial.gain.checked()
        adapters.update(controls)
        worst_match = max(
            abs(z / y - 1) for rec in controls.values() for x, y, z in rec["sizes"]
        )
        note = [
            f"The [strength controls](ACTIVATIONS.md#does-the-direction-of-the-protection-matter-at-equal-strength) match the Frobenius norm of each layer's change. Scaled weakens Plain to match After. Restored-strength amplifies After to match Plain. The largest relative norm mismatch after rounding was {100 * worst_match:.4f}%. These exploratory controls use the same examples.",
            "",
        ]
    meta = read(anchor.DONE)["data"]
    _, parent = anchor.m.layer_trial.file_info(anchor.MODEL)
    rows = []
    for arm, rec in adapters.items():
        for j, split in enumerate(anchor.SPLITS):
            for i, domain in enumerate(anchor.DIAGNOSTICS):
                start = 4 * j + 2 * i
                length, flips, base, now = map(
                    sum, zip(*rec["predictions"][start : start + 2], strict=True)
                )
                rows.append(
                    row(
                        arm,
                        split,
                        domain,
                        length,
                        flips,
                        f"{100 * flips / length:.2f}%",
                        f"{base / length:.5f}",
                        f"{now / length:.5f}",
                    )
                )
    worst = max(max(pair) for pair in meta["errors"])
    cost = adapters["plain"]["bytes"]
    if not all(rec["bytes"] == cost for rec in adapters.values()):
        raise ValueError("Deployment cost mismatch")
    return [
        "### Can we add teacher skills without changing native calculations?",
        "",
        f"These [intact-student adapters](ACTIVATIONS.md#can-we-protect-native-calculations-while-learning-from-the-120b-teacher) add {anchor.fit.PARAMETERS:,} parameters and {cost:,} bytes to the {parent['bytes']:,}-byte model. Each deployment contains {parent['parameters'] + anchor.fit.PARAMETERS:,} stored parameters and occupies {parent['bytes'] + cost:,} bytes in total. Training uses only teacher-derived tool actions, logic and riddles. The protection uses the inputs to sixteen down projections at {meta['positions']:,} distinct token prefixes. The maximum basis check error before adapter rounding was {worst:.2g}.",
        "",
        "Plain is unconstrained. After projects the input rows once after learning. During projects them throughout training. Shuffled permutes the channel coordinates of the same basis at each site. The table compares leading-token changes on the intact student's own prefixes after reloading the adapter. Loss is in nats per response token. Each row covers only one pair. Reserved uses a separate training pair with no role in the projection. None of these supplied prefixes is used in independent evaluation.",
        "",
        *note,
        "| Method | Split | Skill | Positions | Changed | Fraction | Base loss | Edited loss |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def headings(panel):
    from rule_joint_report import categories

    if panel == "year":
        y = trial.year.other
        return (
            y.categories,
            y.categories(y.season.checked("teacher")[0]["teacher"]),
            ("Both Search", "Both Read", "Both Paired search"),
        )
    task = "fresh" if panel == "locked" else panel

    def convert(scores):
        return categories(task, scores)

    teacher = convert(
        holdout.checked(holdout.TEACHER)[0]
        if panel == "locked"
        else trial.t.b.teacher(task)
    )
    return (
        convert,
        teacher,
        ("All searches", "All readings") if task == "direct" else tuple(teacher),
    )


def contrasts(panel, arm, reference, goal, prior, current, labels):
    return [
        row(
            panel,
            arm,
            reference,
            label,
            *trial.t.b.compare(goal[label], prior[label], current[label]),
        )
        for label in labels
    ]


def table(rows):
    return [
        "| Panel | Method | Reference | Skill | Cases | Prior | Solved | Gained | Lost | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def sorting():
    rank = trial.rank
    if not rank.DONE.exists():
        return []
    files = rank.checked()
    _, parent = anchor.m.layer_trial.file_info(anchor.MODEL)
    data = read(rank.DONE)["data"]
    adds = files["sorted"]["bytes"]
    worst = max(rec["error"] for rec in data["sites"])
    rows = []
    for record in data["sites"]:
        for method in rank.ARMS:
            rows.append(
                row(
                    record["site"],
                    method,
                    f"{record['share'][method]:.5f}",
                    *(f"{record[part][method]:+.5f}" for part in ("fit", "check")),
                )
            )
    trials = []
    for method in rank.PROBES:
        for skill in rank.SKILLS:
            n, flips, base, loss = data["tests"][method][skill]
            trials.append(
                row(
                    method,
                    skill,
                    n,
                    flips,
                    f"{100 * flips / n:.2f}%",
                    f"{base:.5f}",
                    f"{loss:.5f}",
                )
            )
    return [
        "### Do the same weight directions separate transfer from native skills?",
        "",
        f"The [sorting experiment](ACTIVATIONS.md#can-we-separate-the-transferred-update-by-its-activations) retains two of four output directions per site in Plain. Each adapter adds {rank.PARAMETERS:,} parameters and {adds:,} bytes. Each whole deployment has {parent['parameters'] + rank.PARAMETERS:,} stored parameters and occupies {parent['bytes'] + adds:,} bytes. Only the adapter shrank. The maximum relative error when reconstructing the update from the two complementary halves was {worst:.2g}.",
        "",
        "Share measures the fraction of the original squared weight change. Fit and Check measure the fraction of the original output energy retained on tool and puzzle examples minus the fraction retained on arithmetic and ordering. These contrasts use the activations with Plain attached throughout. Each split contains 36 tool and puzzle examples and four native calculations. Matched controls the weight change at each site. Magnitude keeps the largest singular directions.",
        "",
        "| Block | Method | Share | Fit | Check |",
        "|---:|---|---:|---:|---:|",
        *rows,
        "",
        "Here the edit runs through the model on the check examples. Prompt and Response substitute Sorted for Plain only before the work begins or only at positions predicting the response. Changed counts differences in leading predictions from the intact student, using the same supplied token histories. Loss is in nats per response token.",
        "",
        "| Method | Skill | Positions | Changed | Fraction | Intact loss | Edited loss |",
        "|---|---|---:|---:|---:|---:|---:|",
        *trials,
        "",
    ]


def by_topic(panel, method, control, goal, prior, current, labels):
    from rule_family_stats import grouped
    from rule_joint_report import families

    if panel not in trial.live.PANELS:
        return []
    rows = []
    for i, label in enumerate(labels[:2]):
        groups = families(panel, reading=bool(i))
        for subset, mask in (
            ("All", set().union(*groups)),
            ("Teacher", goal[label][1]),
        ):
            won, lost, better, worse, tied, p = grouped(
                groups, prior[label][1] & mask, current[label][1] & mask
            )
            rows.append(
                row(
                    panel,
                    method,
                    control,
                    label,
                    subset,
                    won,
                    lost,
                    better,
                    worse,
                    tied,
                    f"{p:.6g}",
                )
            )
    return rows


def behavior(study=anchor, reset=trial.RESET):
    rows, resources, topics = [], [], []
    for panel in trial.PANELS:
        done = [a for a in study.ARMS if trial.marker(a, panel).exists()]
        if not done:
            continue
        convert, goal, labels = headings(panel)
        if panel == "locked":
            raw = holdout.checked(holdout.INTACT)[0]
        elif panel == "fresh":
            raw = trial.checked(reset, panel)[0]
        else:
            files = read(trial.t.isolate.DONE)["files"]
            raw = (
                trial.t.checked("repeat", panel, files)[0]
                if panel == "direct"
                else trial.year.checked("repeat", files)
            )
            if trial.marker(reset, panel).exists():
                trial.checked(reset, panel)
        scores = {"intact": convert(raw)}
        if study == trial.rank:
            scores["plain"] = convert(trial.checked("plain", panel)[0])
        if study == trial.gain:
            for key in ("plain", "after"):
                scores[key] = convert(trial.checked(key, panel)[0])
        for method in done:
            result, (seconds, buffers) = trial.checked(method, panel)
            scores[method] = convert(result)
            resources.append(
                row(panel, method, f"{seconds:.2f}", f"{sum(buffers.values()):,.2f}")
            )
        for method in done:
            controls = ["intact"]
            if study == trial.gain:
                controls.extend(["plain", "after"])
            if study == trial.rank:
                controls.append("plain")
                if method == "sorted":
                    controls.extend(k for k in done if k != method)
            elif method in ("after", "during"):
                names = (
                    ("plain",) if method == "after" else ("plain", "after", "shuffled")
                )
                controls.extend(k for k in names if k in scores)
            for control in controls:
                topics.extend(
                    by_topic(
                        panel,
                        method,
                        control,
                        goal,
                        scores[control],
                        scores[method],
                        labels,
                    )
                )
                rows.extend(
                    contrasts(
                        panel,
                        method,
                        control,
                        goal,
                        scores[control],
                        scores[method],
                        labels,
                    )
                )
    if not rows:
        return []
    title = {
        anchor: "### Did native protection survive independent generation?",
        trial.rank: "### Did sorting preserve decisions with half the adapter?",
        trial.gain: "### Did projection help at equal weight strength?",
    }
    return [
        title[study],
        "",
        "The intact reference is the matched rerun. Direct combines two offline catalogs with 24 tokens per action. Year requires correct decisions on the same cases under two phrasings. Fresh denotes the reused reasoning panel. Locked denotes the separate draw. Each reasoning pair requires both answers. Each game requires two tests and the exact order. The last five columns track successes of the 120B teacher.",
        "",
        *table(rows),
        *(
            [
                "Each topic includes several related decisions. Better, Worse and Tied compare the total successes within each of 24 catalog topics on Direct or twelve topics on Year. Teacher restricts both scores to cases the teacher solved. The exploratory two-sided permutation test exchanges the two files within whole topics, assuming exchangeability under the null. Values have no correction for multiple comparisons.",
                "",
                "| Panel | Method | Reference | Skill | Subset | Gained | Lost | Better | Worse | Tied | Grouped p |",
                "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *topics,
                "",
            ]
            if topics
            else []
        ),
        "Inference seconds sum the time spent in generation calls. Buffers include the adapter and the server's model, compute and KV allocations. The procedure requires neither teacher nor projection matrices at runtime.",
        "",
        "| Panel | Method | Seconds | MiB |",
        "|---|---|---:|---:|",
        *resources,
        "",
    ]


def curricula():
    rows = []
    k = "sequence4"
    for panel in smaller.PANELS:
        done = [
            a
            for a in smaller.fit.FAMILIES["self"]
            if smaller.marker(k, a, panel).exists()
        ]
        if not done:
            continue
        convert, goal, labels = headings(panel)
        scores = {}
        for method in done:
            scores[method] = convert(smaller.checked(k, method, panel)[0])
        for method in done:
            ref = holdout.REFERENCES[method].removeprefix(k + "-")
            if ref == "spread":
                scores[ref] = convert(smaller.checked(k, ref, panel)[0])
            if ref in scores:
                rows.extend(
                    contrasts(
                        panel, method, ref, goal, scores[ref], scores[method], labels
                    )
                )
        if "self-best" in scores and "self-other" in scores:
            rows.extend(
                contrasts(
                    panel,
                    "self-best",
                    "self-other",
                    goal,
                    scores["self-other"],
                    scores["self-best"],
                    labels,
                )
            )
    if not rows:
        return []
    return [
        "### Did the training changes recover the same teacher decisions?",
        "",
        "These [four-block comparisons](ACTIVATIONS.md#can-a-smaller-file-perform-the-whole-calculation-on-its-own) use identical deployed sizes. Short repeats Spread with smaller batches. Chain expands the subtraction steps. Math and Both use the intact student's verified work on arithmetic alone or with ordering. Best and Other add a residual penalty to Both on different positions. Gained and Lost are paired changes against the listed reference. Teacher gains and losses restrict the same comparison to teacher successes.",
        "",
        *table(rows),
    ]


def intact():
    return (
        study()
        + behavior()
        + sorting()
        + behavior(trial.rank, trial.RANK_RESET)
        + behavior(trial.gain, trial.GAIN_RESET)
    )


def report():
    return curricula() + intact()
