"""Report intact-student transfer and changes that coincide on the very same tasks."""

import rule_anchor_errors as errors
import rule_anchor_logic as logic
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


def reasoning_row(panel, name, scores, baseline, teacher):
    def unaided(data):
        if "evidence" not in data["groups"]:
            raise ValueError("Missing supplied evidence group")
        return {
            (domain, key)
            for domain, keys in data["groups"].items()
            if domain != "evidence"
            for key in keys
        }

    old = unaided(baseline)
    solved = unaided(scores)
    target = {item for item in teacher["All pairs"][1] if item[0] != "evidence"}
    return row(
        panel,
        name,
        scores["answers"],
        len(solved),
        len(solved - old),
        len(old - solved),
        len(target & solved),
        len(target - solved),
        len(scores["groups"]["evidence"]),
        len(scores["wins"]),
        f"{scores['tokens']:,}",
        f"{scores['seconds']:.2f}",
        f"{scores['buffers']:,.2f}",
    )


def reasoning_table(lines):
    if not lines:
        return []
    return [
        "Answers counts individual correct answers out of 112. Unaided counts the 48 pairs without supplied evidence. Gains and losses compare those pairs with the intact rerun. Kept and Missed refer only to the teacher's successful unaided pairs. Evidence counts the eight supplied-evidence pairs separately. Games counts strict wins out of twelve. Tokens cover question responses only. Inference seconds include the games.",
        "",
        "| Panel | File | Answers | Unaided | Gained | Lost | Kept | Missed | Evidence | Games | Tokens | Seconds | MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def behavior(study=anchor, reset=trial.RESET):
    rows, resources, topics, stages = [], [], [], []
    reasoning, profiles = [], []
    losses = []
    for panel in trial.PANELS:
        done = [a for a in study.ARMS if trial.marker(a, panel).exists()]
        if not done:
            continue
        convert, goal, labels = headings(panel)
        if panel == "locked":
            raw = holdout.checked(holdout.INTACT)[0]
        elif panel == "fresh":
            raw = trial.checked(
                trial.RESET if study in trial.WIDTH_STUDIES else reset, panel
            )[0]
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
        if panel in ("fresh", "locked"):
            reasoning.append(reasoning_row(panel, "intact", raw, raw, goal))
            suite = holdout if panel == "locked" else trial.c.fresh
            cases = suite.panel()[0]
            original = (
                holdout.marker(holdout.INTACT)
                if panel == "locked"
                else trial.marker(
                    trial.RESET if study in trial.WIDTH_STUDIES else reset, panel
                )
            )
            profiles.extend(
                [
                    logic.profile(
                        panel, "teacher", cases, read(suite.marker("teacher"))
                    ),
                    logic.profile(panel, "intact", cases, read(original)),
                ]
            )
        if study == trial.rank:
            scores["plain"] = convert(trial.checked("plain", panel)[0])
        if study in (*trial.WIDTH_STUDIES, trial.turn):
            parent = trial.checked(study.PARENT, panel)[0]
            scores[study.PARENT] = convert(parent)
            if panel in ("fresh", "locked"):
                reasoning.append(reasoning_row(panel, study.PARENT, parent, raw, goal))
                profiles.append(
                    logic.profile(
                        panel,
                        study.PARENT,
                        cases,
                        read(trial.marker(study.PARENT, panel)),
                    )
                )
        if study == trial.keep:
            scores[study.SHIELD] = convert(trial.checked(study.SHIELD, panel)[0])
        if study in (trial.gain, trial.route):
            for key in ("plain", "after"):
                scores[key] = convert(trial.checked(key, panel)[0])
        for method in done:
            result, (seconds, buffers) = trial.checked(method, panel)
            scores[method] = convert(result)
            if panel in ("fresh", "locked"):
                reasoning.append(reasoning_row(panel, method, result, raw, goal))
                profiles.append(
                    logic.profile(
                        panel, method, cases, read(trial.marker(method, panel))
                    )
                )
            else:
                resources.append(
                    row(
                        panel, method, f"{seconds:.2f}", f"{sum(buffers.values()):,.2f}"
                    )
                )
        stages.extend(errors.rows(panel, done))
        if study in trial.PACKED_STUDIES:
            losses.extend(errors.rows(panel, done, study.PARENT))
        if study in (
            trial.choice,
            *trial.budget.STUDIES,
            trial.local,
            trial.handoff,
            trial.mix,
            trial.center,
            trial.contrast,
            *trial.port.STUDIES,
            *trial.groups.STUDIES,
            *trial.gates.STUDIES,
            trial.pull,
            trial.sites,
            trial.slope,
            trial.calc,
            trial.tradeoff,
            trial.paired,
            trial.spaces,
            trial.math_guard,
            trial.compact,
            trial.compact_math,
            trial.vote,
            trial.attention,
            trial.span,
            trial.port138,
            *trial.LAST_STUDIES,
        ):
            for method in done:
                for ref in study.CONTROLS[method]:
                    if ref not in scores and trial.marker(ref, panel).is_file():
                        scores[ref] = convert(trial.checked(ref, panel)[0])
        for method in done:
            controls = ["intact"]
            if study == trial.turn:
                controls.append(study.PARENT)
                if method in study.EDITS and "rotated" in done:
                    controls.append("rotated")
                if method == "away" and "toward" in done:
                    controls.append("toward")
            if study == trial.keep:
                controls.append(study.SHIELD)
            if study in (trial.card, trial.keep, trial.prefix, trial.stride):
                controls.append(study.PARENT)
                if method == study.ARMS[0]:
                    controls.extend(k for k in done if k != method)
            if study == trial.product:
                controls.append(study.PARENT)
                other = method.replace("-high", "-low")
                if other != method and other in done:
                    controls.append(other)
                if method == "product-high" and "grow-high" in done:
                    controls.append("grow-high")
            if study in (
                trial.trade,
                trial.choice,
                *trial.budget.STUDIES,
                trial.local,
                trial.handoff,
                trial.mix,
                trial.center,
                trial.contrast,
                *trial.port.STUDIES,
                *trial.groups.STUDIES,
                *trial.gates.STUDIES,
                trial.pull,
                trial.sites,
                trial.slope,
                trial.calc,
                trial.tradeoff,
                trial.paired,
                trial.spaces,
                trial.math_guard,
                trial.compact,
                trial.compact_math,
                trial.vote,
                trial.attention,
                trial.span,
                trial.port138,
                *trial.LAST_STUDIES,
            ):
                controls.extend(k for k in study.CONTROLS[method] if k in scores)
            if study == trial.narrow:
                controls.append(study.PARENT)
                if method != "bare":
                    controls.append("bare")
                if method == "shield":
                    controls.extend(k for k in done if k not in (method, "bare"))
            if study in (trial.gain, trial.route):
                controls.extend(["plain", "after"])
            if study == trial.route and method == "selective":
                controls.extend(k for k in done if k != method)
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
        trial.route: "### Did the restored updates recover whole decisions?",
        trial.narrow: "### Which teacher decisions survive the narrower deployment?",
        trial.product: "### Did restoring physical weights recover independent decisions?",
        trial.trade: "### Did the group exchanges preserve independent decisions?",
        trial.choice: "### Did ranking complete responses preserve independent decisions?",
        **{
            s: (
                f"### Did boundary alignment help with {s.budget} groups per layer on average?"
                if s.prior
                else f"### Did accounting for later cuts help with {s.budget} groups per layer on average?"
            )
            for s in trial.budget.STUDIES
        },
        trial.center: "### Did the projection correct independent searches?",
        trial.contrast: "### Did the signed edits preserve the database calls?",
        **{
            s: f"### Did the copied edit preserve {s.PARENT} decisions?"
            for s in trial.port.STUDIES
        },
        **{
            s: f"### Did new channel groups preserve {s.PARENT} decisions?"
            for s in trial.groups.STUDIES
        },
        **{
            s: f"### Did testing layer replacements preserve {s.PARENT} decisions?"
            for s in trial.gates.STUDIES
        },
        trial.pull: "### Did the adapter repair survive complete decisions?",
        trial.sites: "### Did selecting four adapter layers preserve completed decisions?",
        trial.slope: "### Did cutting three more groups per layer preserve independent decisions?",
        trial.calc: "### Did the arithmetic exchanges preserve independent decisions?",
        trial.tradeoff: "### Did the four restorations preserve independent decisions at the same cost?",
        trial.paired: "### Did paired distillation improve autonomous decisions?",
        trial.spaces: "### Which adapter subspaces preserved independent decisions?",
        trial.math_guard: "### Did arithmetic training keep independent searches?",
        trial.compact: "### Did refitting at 1.38 GB restore searches?",
        trial.pairs.SMALL: "### Can two channels preserve the smaller file's searches?",
        trial.pairs.WIDE: "### Can two channels preserve the wider file's searches?",
        trial.inside: "### Do corrected internal codes recover autonomous decisions?",
        trial.rounding: "### Does preserving vocabulary scores retain autonomous search?",
        trial.bits: "### Can the reduced precision file still request evidence?",
        trial.conditional.SMALL: "### Does waiting for evidence help searches at 1.38 GB?",
        trial.conditional.WIDE: "### Does waiting for evidence help searches at 1.62 GB?",
        trial.project.SMALL: "### What does the last projection retain at 1.38 GB?",
        trial.project.WIDE: "### What does the last projection retain at 1.62 GB?",
        trial.port138: "### Can the narrower correction preserve independent searches?",
        trial.span: "### How does folding the correction affect independent search and reasoning?",
        trial.attention: "### Does the attention edit retain autonomous searches?",
        trial.vote: "### Did the tied rows improve independent decisions?",
        trial.compact_math: "### Did arithmetic protection transfer to the narrower student?",
        trial.mix: "### Did predicted combinations preserve independent decisions?",
        trial.handoff: "### Did the two restoration orders predict independent decisions?",
        trial.local: "### Did local reconstruction restore independent decisions?",
        trial.stride: "### Do eighth-strength edits preserve independent decisions?",
        trial.prefix: "### Did prefix distillation improve independent reasoning and tools?",
        trial.keep: "### Did protection recover lost searches after reloading?",
        trial.card: "### Does card-dependent editing restore complete searches?",
        trial.turn: "### Do changes to the calculation assignment affect independent decisions?",
    }
    return [
        title[study],
        "",
        "The intact reference is the matched rerun. Direct combines two offline catalogs with 24 tokens per action. Year requires correct decisions on the same cases under two phrasings. Fresh denotes the reused reasoning panel. Locked denotes the separate draw. Each reasoning pair requires both answers. Each game requires two tests and the exact order. The last five columns track successes of the 120B teacher.",
        "",
        *reasoning_table(reasoning),
        *logic.table(profiles),
        *table(rows),
        *errors.table(stages),
        *errors.table(
            losses,
            study.PARENT
            if study
            in (
                trial.local,
                trial.handoff,
                trial.mix,
                trial.center,
                trial.contrast,
                *trial.port.STUDIES,
                *trial.groups.STUDIES,
                *trial.gates.STUDIES,
                trial.pull,
                trial.sites,
                trial.slope,
                trial.calc,
                trial.tradeoff,
                trial.paired,
                trial.spaces,
                trial.math_guard,
                trial.compact,
                trial.compact_math,
                trial.vote,
                trial.attention,
                trial.span,
                trial.port138,
                *trial.LAST_STUDIES,
            )
            else ("During" if study in trial.budget.STUDIES else "Shield"),
        ),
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


def reconstruction():
    from statistics import mean

    route = trial.route
    if not route.DONE.exists():
        return []
    files = route.checked()
    data = read(route.DONE)["data"]
    _, base = anchor.m.layer_trial.file_info(anchor.MODEL)
    reference = anchor.checked()["plain"]
    details = []
    for name, item in files.items():
        if item["bytes"] != reference["bytes"] or any(
            (n, loss) != (z, old)
            for (n, _, loss, _), (z, _, old, _) in zip(
                item["predictions"], reference["predictions"], strict=True
            )
        ):
            raise ValueError("Changed cost or native replay")
        err, leak, norm = zip(*item["layers"], strict=True)
        details.append(
            row(
                name,
                f"{mean(err):.4f}",
                f"{max(leak):.5f}",
                f"{mean(norm):.4f}",
                *(sum(t[1] for t in item["predictions"][i : i + 4]) for i in (0, 4)),
            )
        )
    checks = []
    outcomes = []
    for split in ("fit", "check"):
        for name in (*route.STAGES, *route.ARMS):
            rec = data[split][name]
            results = rec["skills"]
            checks.append(
                row(
                    split,
                    name,
                    results["web"][0],
                    *rec["pair"],
                    *(results[key][2] for key in route.SKILLS),
                )
            )
            for key in route.SKILLS:
                n, first, exact, loss = results[key]
                outcomes.append(row(split, name, key, n, first, exact, f"{loss:.4f}"))
    return [
        "### Can we restore teacher actions outside the protected directions?",
        "",
        f"These [four weight edits](ACTIVATIONS.md#can-a-protected-update-learn-when-to-ask-for-the-missing-card) start with After. They use {data['positions']:,} positions at each of sixteen sites. Each file has {base['parameters'] + route.fit.PARAMETERS:,} stored parameters and occupies {base['bytes'] + reference['bytes']:,} bytes including the adapter. Error is the mean across layers of the residual norm divided by the target norm. Leakage is the largest fraction of the fitted correction's norm lying in the protected space after rounding. Size is the mean ratio of each layer's update norm to Plain. The last columns count changed leading predictions on the same native response positions used for the protection study.",
        "",
        "| Method | Error | Leakage | Size | Protected changes | Reserved changes |",
        "|---|---:|---:|---:|---:|---:|",
        *details,
        "",
        "Plain-prompt and Plain-response activate Plain only in the specified segment. Other positions use After. These are temporary interventions. The four trained methods run a single static edit throughout. Each pair has the same question and unrelated measurement. Only the presence of the requested database card differs. Pair first requires correct leading tokens in both cases. Pair full also requires every token of each first command through its terminator, with earlier correct tokens supplied. The remaining columns give counts of exact first commands or puzzle responses in each group. Each puzzle column has six examples.",
        "",
        "| Set | Method | Pairs | Pair first | Pair full | Database | Both | Web | Read | Logic | Riddle |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *checks,
        "",
        "Loss averages nats per token within each response and then averages over examples. The calibration and check sets use different prompts. These results are separate from free generation.",
        "",
        "| Set | Method | Skill | Cases | First | Full | Loss |",
        "|---|---|---|---:|---:|---:|---:|",
        *outcomes,
        "",
    ]


def narrower():
    n = trial.narrow
    if not n.DONE.exists():
        return []
    cfg = n.config()
    result = n.checked()
    storage, tests = [], []
    for name in n.ARMS:
        rec = result["files"].get(name)
        layers = rec["layers"] if rec else []
        storage.append(
            row(
                name,
                f"{cfg['parameters'] + (n.parameters(name) if rec else 0):,}",
                f"{cfg['bytes'] + (rec['bytes'] if rec else 0):,}",
                f"{sum(v for v, _ in layers) / len(layers):.5f}" if layers else "—",
                f"{max(v for _, v in layers):.5f}" if name in n.DOUBLE else "—",
            )
        )
    for group in n.GROUPS:
        for name in n.ROLES:
            count, parent, core, loss = result["predictions"][name][group]
            tests.append(row(group, name, count, parent, core, f"{loss:.5f}"))
    return [
        "### How much of the protected model fits in the smaller file?",
        "",
        "The [two-pass repair](ACTIVATIONS.md#can-protection-survive-a-real-reduction-to-269b) starts from the same physical 6,144-channel cut in each layer. Bare removes the channels. Slice copies only the surviving columns of During. Core fits the narrow model to During on native calculations. Free, Shield and Shuffle add a second correction on tools and puzzles with unrestricted, protected and permuted input directions respectively. Each total includes the exported adapter.",
        "",
        "Error averages the ratio of residual mismatch after and before the last fitted correction at each layer on that pass's inputs. Leakage is the maximum fraction of the rounded second input factor's norm in Core's measured activation space. These ratios do not measure independent problem solving.",
        "",
        "| File | Stored parameters | Bytes | Error | Leakage |",
        "|---|---:|---:|---:|---:|",
        *storage,
        "",
        "Changes count disagreements in leading predictions given the same correct token prefixes. Loss is in nats per response token. Check examples were excluded from the repair but the intermediate model During has seen the transfer lessons.",
        "",
        "| Split | Model | Positions | Changes from During | Changes from Core | Loss |",
        "|---|---|---:|---:|---:|---:|",
        *tests,
        "",
    ]


def intact():
    import rule_anchor_flip
    import rule_balance_parts
    import rule_balance_path_report
    import rule_budget_boundary
    import rule_budget_panel
    import rule_budget_report
    import rule_budget_time
    import rule_card_contrast_report
    import rule_card_port_report
    import rule_card_pull_report
    import rule_card_sites_report
    import rule_choice_map_report
    import rule_cold_finish
    import rule_cold_room_report
    import rule_compact_report
    import rule_conservation
    import rule_exchange_report
    import rule_final_channels
    import rule_group_gate_report
    import rule_group_report
    import rule_group_slope_report
    import rule_handoff_report
    import rule_kept_report
    import rule_letter_roles
    import rule_local_fidelity
    import rule_local_report
    import rule_local_switch
    import rule_margin_trace_report
    import rule_margin_trade_report
    import rule_math_guard_report
    import rule_narrow_report
    import rule_pair_distill_report
    import rule_pair_spaces_report
    import rule_prefix_report
    import rule_product_alone_report
    import rule_product_copy_report
    import rule_product_trade_report
    import rule_protection_fate
    import rule_slot_rules
    import rule_stage_report
    import rule_station_report
    import rule_stride_report
    import rule_switch_gap
    import rule_tool_center_report
    import rule_verdict_audit
    import rule_verdict_grid
    import rule_verdict_report
    import rule_verdict_search
    import rule_vote_decode
    import rule_vote_depth_report
    import rule_vote_finish
    import rule_vote_head
    import rule_vote_normal
    import rule_vote_port_eval
    import rule_vote_position
    import rule_vote_product_report
    import rule_vote_project_report
    import rule_vote_report
    import rule_vote_unseen
    import rule_width_mix_report
    import rule_width_repeat

    return (
        study()
        + behavior()
        + sorting()
        + behavior(trial.rank, trial.RANK_RESET)
        + behavior(trial.gain, trial.GAIN_RESET)
        + reconstruction()
        + behavior(trial.route, trial.ROUTE_RESET)
        + narrower()
        + behavior(trial.narrow, trial.NARROW_RESET)
        + rule_narrow_report.diagnostics()
        + behavior(trial.card, trial.CARD_RESET)
        + rule_kept_report.diagnostics()
        + behavior(trial.keep, trial.KEEP_RESET)
        + rule_kept_report.losses()
        + rule_station_report.report()
        + rule_conservation.report()
        + rule_exchange_report.report()
        + rule_prefix_report.report()
        + behavior(trial.prefix, trial.PREFIX_RESET)
        + rule_stride_report.report()
        + behavior(trial.stride, trial.STRIDE_RESET)
        + rule_product_copy_report.report()
        + rule_product_trade_report.report()
        + rule_choice_map_report.report()
        + rule_budget_report.report()
        + rule_product_alone_report.report()
        + behavior(trial.product, trial.PRODUCT_RESET)
        + behavior(trial.trade, trial.TRADE_RESET)
        + behavior(trial.choice, trial.CHOICE_RESET)
        + [line for s in trial.budget.STUDIES for line in behavior(s, s.reset)]
        + rule_local_report.report()
        + rule_local_fidelity.report()
        + behavior(trial.local, trial.local.reset)
        + rule_handoff_report.report()
        + behavior(trial.handoff, trial.handoff.reset)
        + rule_final_channels.report()
        + rule_switch_gap.report()
        + rule_tool_center_report.report()
        + behavior(trial.center, trial.center.reset)
        + rule_card_contrast_report.deployment(trial.center)
        + rule_card_contrast_report.report()
        + behavior(trial.contrast, trial.contrast.reset)
        + rule_card_contrast_report.deployment(trial.contrast)
        + [
            line
            for s in trial.port.STUDIES
            for line in (
                rule_card_port_report.report(s)
                + behavior(s, s.reset)
                + rule_card_contrast_report.deployment(s)
            )
        ]
        + [
            line
            for s in trial.groups.STUDIES
            for line in (
                rule_group_report.report(s)
                + behavior(s, s.reset)
                + rule_card_contrast_report.deployment(s)
            )
        ]
        + [
            line
            for s in trial.gates.STUDIES
            for line in (
                rule_group_gate_report.report(s)
                + behavior(s, s.reset)
                + rule_card_contrast_report.deployment(s)
            )
        ]
        + rule_card_pull_report.report()
        + behavior(trial.pull, trial.pull.reset)
        + rule_card_contrast_report.deployment(trial.pull)
        + rule_card_sites_report.report()
        + behavior(trial.sites, trial.sites.reset)
        + rule_card_contrast_report.deployment(trial.sites)
        + rule_group_slope_report.report()
        + behavior(trial.slope, trial.slope.reset)
        + rule_card_contrast_report.deployment(trial.slope)
        + rule_margin_trace_report.report()
        + rule_margin_trade_report.report()
        + behavior(trial.tradeoff, trial.tradeoff.reset)
        + rule_card_contrast_report.deployment(trial.tradeoff)
        + rule_balance_path_report.report()
        + behavior(trial.calc, trial.calc.reset)
        + rule_card_contrast_report.deployment(trial.calc)
        + rule_cold_room_report.report()
        + rule_cold_finish.results()
        + rule_slot_rules.report()
        + rule_pair_distill_report.report()
        + behavior(trial.paired, trial.paired.reset)
        + rule_card_contrast_report.deployment(trial.paired)
        + rule_pair_spaces_report.report()
        + behavior(trial.spaces, trial.spaces.reset)
        + rule_card_contrast_report.deployment(trial.spaces)
        + rule_math_guard_report.retention()
        + rule_verdict_audit.report()
        + rule_verdict_report.report()
        + rule_verdict_search.report()
        + rule_verdict_grid.report()
        + rule_vote_report.report()
        + rule_vote_finish.report()
        + rule_vote_depth_report.report()
        + rule_vote_unseen.report()
        + rule_vote_position.report()
        + rule_vote_port_eval.report()
        + rule_vote_decode.report()
        + rule_vote_head.report()
        + rule_vote_normal.report()
        + rule_vote_project_report.report()
        + rule_vote_product_report.report()
        + behavior(trial.vote, trial.vote.reset)
        + rule_card_contrast_report.deployment(trial.vote)
        + behavior(trial.attention, trial.attention.reset)
        + rule_card_contrast_report.deployment(trial.attention)
        + behavior(trial.span, trial.span.reset)
        + rule_card_contrast_report.deployment(trial.span)
        + behavior(trial.port138, trial.port138.reset)
        + rule_card_contrast_report.deployment(trial.port138)
        + behavior(trial.project.SMALL,trial.project.SMALL.reset)
        + rule_card_contrast_report.deployment(trial.project.SMALL)
        + behavior(trial.project.WIDE,trial.project.WIDE.reset)
        + rule_card_contrast_report.deployment(trial.project.WIDE)
        + behavior(trial.pairs.SMALL,trial.pairs.SMALL.reset)
        + rule_card_contrast_report.deployment(trial.pairs.SMALL)
        + behavior(trial.pairs.WIDE,trial.pairs.WIDE.reset)
        + rule_card_contrast_report.deployment(trial.pairs.WIDE)
        + behavior(trial.conditional.SMALL,trial.conditional.SMALL.reset)
        + rule_card_contrast_report.deployment(trial.conditional.SMALL)
        + behavior(trial.conditional.WIDE,trial.conditional.WIDE.reset)
        + rule_card_contrast_report.deployment(trial.conditional.WIDE)
        + behavior(trial.bits,trial.bits.reset)
        + rule_card_contrast_report.deployment(trial.bits)
        + behavior(trial.rounding,trial.rounding.reset)
        + rule_card_contrast_report.deployment(trial.rounding)
        + behavior(trial.inside,trial.inside.reset)
        + rule_card_contrast_report.deployment(trial.inside)
        + rule_math_guard_report.report()
        + behavior(trial.math_guard, trial.math_guard.reset)
        + rule_card_contrast_report.deployment(trial.math_guard)
        + rule_compact_report.contrasts()
        + rule_protection_fate.report()
        + rule_compact_report.exports()
        + rule_compact_report.deployment()
        + behavior(trial.compact, trial.compact.reset)
        + rule_card_contrast_report.deployment(trial.compact)
        + behavior(trial.compact_math, trial.compact_math.reset)
        + rule_card_contrast_report.deployment(trial.compact_math)
        + rule_width_mix_report.report()
        + rule_width_repeat.report()
        + behavior(trial.mix, trial.mix.reset)
        + rule_budget_boundary.report()
        + rule_budget_panel.report()
        + rule_budget_time.report()
        + rule_balance_parts.report()
        + rule_letter_roles.report()
        + rule_narrow_report.openings()
        + rule_local_switch.outcomes()
        + rule_narrow_report.outcomes()
        + rule_anchor_flip.summary()
        + rule_anchor_flip.report()
        + behavior(trial.turn, trial.TURN_RESET)
        + rule_stage_report.report()
    )


def report():
    return curricula() + intact()
