"""Count legal first requests and complete grounded decisions independently."""

import rule_card_live as live
from followups import row
from width_study import read

w = live.w


def panels(task):
    if task == "direct":
        return {"first": live.c.g.t.task.panel(), "second": live.c.g.panel()}
    book = live.season.b.load()
    return {key: live.season.panel(book, key) for key in live.season.LABELS}


def counts(questions, actions, wins):
    # Keep the same case id in both wordings of the other-year test.
    result = {
        k: set()
        for k in (
            "legal",
            "correct",
            "database",
            "web",
            "unneeded",
            "missing",
            "absent",
            "malformed",
        )
    }
    for q, r in zip(questions, actions, strict=True):
        if r["uid"] != q["uid"]:
            raise ValueError("Question mismatch")
        case = (q["name"], q["condition"], q["above"])
        command, argument, _ = r["actions"][0]
        needs = q["need"] in ("both", "catalog")
        if command in ("invalid", "cutoff"):
            result["malformed"].add(case)
        if command == "facts":
            if needs:
                result["legal"].add(case)
                if argument == q["name"]:
                    result["correct"].add(case)
            else:
                result["unneeded"].add(case)
        if needs:
            result["missing"].add(case)
            if case in wins:
                result["database"].add(case)
        else:
            result["absent"].add(case)
            if case in wins:
                result["web"].add(case)
    if (
        not result["database"] <= result["correct"]
        or result["web"] | result["database"] != wins
        or len(result["missing"] | result["absent"]) != len(questions)
    ):
        raise ValueError("Inconsistent complete searches")
    return result


ERRORS = ("next", "extra", "invalid_end", "citation", "verdict")


def classify(q, actions, cat, initial="facts"):
    e = live.c.g.e
    required = [(a, e.keys(q)[a]) for a in e.NEEDS[q["need"]]]
    parsed = [tuple(a[:2]) for a in actions]
    if not required or required[0][0] != initial or parsed[0] != required[0]:
        raise ValueError("Expected a correct initial request")
    if parsed[: len(required)] != required:
        return "next"
    if len(parsed) > len(required) + 1 or parsed[-1][0] in ("web", "facts"):
        return "extra"
    if parsed[-1][0] != "answer":
        return "invalid_end"
    verdict, card, number = parsed[-1][1].split()
    if card != q["card"] or float(number) != cat[q["month"]]["magnitude"]:
        return "citation"
    if verdict != e.target(q, cat):
        return "verdict"
    return "database" if initial == "facts" else "web"


def failures(qs, rows, cat, hits):
    groups = {k: set() for k in (*ERRORS, "database")}
    for q, item in zip(qs, rows, strict=True):
        case = (q["name"], q["condition"], q["above"])
        if case in hits["correct"]:
            groups[classify(q, item["actions"], cat)].add(case)
    if groups.pop("database") != hits["database"] or sum(
        map(len, groups.values())
    ) + len(hits["database"]) != len(hits["correct"]):
        raise ValueError("Database outcomes did not partition requests")
    return groups


def evaluate(task, k):
    import rule_joint_report as r

    if k in ("base", "intact"):
        data = read(live.original(task, k))["data"]
        files = w.trace.inventory(live.base(k))
        raw = (
            live.t.checked(live.base(k), "direct", files)[0]
            if task == "direct"
            else live.year.checked(live.base(k), files)
        )
    else:
        raw, data = live.checked(k, task)
    grouped = {}
    cat = (
        read(live.c.g.h.x.h.SNAPSHOT)
        if task == "direct"
        else live.season.b.load().catalog
    )
    for key, panel in panels(task).items():
        wins = raw[key]["tools" if task == "direct" and key == "first" else "minimal"]
        grouped[key] = counts(panel, data[key]["rows"], wins)
        grouped[key].update(failures(panel, data[key]["rows"], cat, grouped[key]))
    if task == "direct":
        values = r.categories(task, raw)
        performance = (values["All searches"][1], values["All readings"][1])
    else:
        values = live.year.other.categories(raw)
        performance = (values["Both Search"][1], values["Both Read"][1])
    seconds = sum(data[key]["seconds"] for key in ("first", "second"))
    return grouped, performance, seconds, sum(data["buffers"].values())


def transition(before, after):
    if any(before[k] != after[k] for k in ("missing", "absent")):
        raise ValueError("Different evaluation panels")
    old, new = before["malformed"], after["malformed"]
    common = before["correct"] & after["correct"]
    completed = after["database"] | after["web"]
    if (completed | after["correct"]) & new:
        raise ValueError("Invalid opening scored as correct")
    return (
        len(old),
        len(old - new),
        len(new - old),
        len(old & completed),
        len(common),
        len(before["database"] & common),
        len(after["database"] & common),
        len(after["correct"] - before["correct"]),
        len(before["correct"] - after["correct"]),
    )


def tables(task, breakdown=None, paired=None):
    import rule_joint_report as r

    files = [
        k for k in (*live.ARMS, *live.LATE, *live.GRID) if live.marker(k, task).exists()
    ]
    intact = [
        k
        for k in (*live.INTACT, *live.FOLLOW, *live.GUARD)
        if live.marker(k, task).exists()
    ]
    if intact:
        files.extend(["intact", *intact])
    if not files:
        return [], [], []
    if task == "direct":
        teacher = r.categories(task, live.t.b.teacher(task))
        ref = [teacher["All searches"][1], teacher["All readings"][1]]
    else:
        teacher = live.year.other.categories(
            live.season.checked("teacher")[0]["teacher"]
        )
        ref = [teacher["Both Search"][1], teacher["Both Read"][1]]
    rows = []
    stages = []
    costs = []
    parents = {}
    for k in ("base", *files):
        counts_by_panel, results, seconds, mem = evaluate(task, k)
        if k in ("base", "intact"):
            original = results
        if task == "direct":
            parts = {
                "Direct": {
                    key: {
                        (side, item)
                        for side in counts_by_panel
                        for item in counts_by_panel[side][key]
                    }
                    for key in counts_by_panel["first"]
                }
            }
        else:
            parts = {
                live.season.LABELS[key]: values
                for key, values in counts_by_panel.items()
            }
            parts["Both"] = {
                key: counts_by_panel["first"][key] & counts_by_panel["second"][key]
                for key in counts_by_panel["first"]
            }
        for panel, ids in parts.items():
            if k in live.guard.PARENTS:
                parents[panel, k] = ids
            if paired is not None and panel != "Both" and k in live.guard.POLICIES:
                parent = live.guard.PARENTS[live.guard.POLICIES[k][0]]
                paired.append(row(panel, k, *transition(parents[panel, parent], ids)))
            if breakdown is not None and panel != "Both" and ids["correct"]:
                breakdown.append(
                    row(
                        panel,
                        k,
                        *(len(ids[v]) for v in ("correct", *ERRORS, "database")),
                    )
                )
            stages.append(
                row(
                    panel,
                    k,
                    *(
                        len(ids[label])
                        for label in (
                            "missing",
                            "legal",
                            "correct",
                            "database",
                            "web",
                            "absent",
                            "unneeded",
                            "malformed",
                        )
                    ),
                )
            )
        if len(results[0]) != len(ids["database"]) + len(ids["web"]):
            raise ValueError("Inconsistent intersection")
        for name, before, now, goal in zip(
            ("Search", "Reading"), original, results, ref, strict=True
        ):
            rows.append(
                row(
                    task,
                    k,
                    name,
                    len(now),
                    len(now - before),
                    len(before - now),
                    len(goal & now),
                    len(goal - now),
                    len(goal & (now - before)),
                    len(goal & (before - now)),
                )
            )
        costs.append(row(task, k, f"{seconds:.2f}", f"{mem:,.2f}"))
    return rows, stages, costs


def report():
    if not w.DONE.exists():
        return []
    files = w.checked()
    outcomes = []
    stages = []
    costs = []
    breakdown = []
    paired = []
    for task in live.PANELS:
        a, z, c = tables(task, breakdown, paired)
        outcomes += a
        stages += z
        costs += c
    if not outcomes:
        return []
    first = files["write4"]
    src = w.trace.inventory(w.BASE)[w.BASE]
    return (
        [
            "### Can a rank-one edit recover the database command?",
            "",
            f"The [write experiment](ACTIVATIONS.md#can-a-rank-one-write-turn-the-readout-into-a-database-request) attaches one adapter to the down projection in original block 15 of cross010. The unchanged base has {src['parameters']:,} stored parameters and {src['bytes']:,} bytes. Each rank-one adapter adds {first['parameters']:,} parameters and {first['bytes']:,} bytes. It operates at every position. Write4 is the primary matched fit. Write2 and write8 halve and double its strength. Permuted4 scrambles the training signal, constant4 fits a half-strength target everywhere, and opposite4 reverses the matched write. Restored reloads the original file without an adapter and must reproduce every recorded action.",
            "",
            "Files beginning with late use the [same training rule at the final block](ACTIVATIONS.md#can-the-final-block-use-its-own-activations-to-request-a-card). They read from and write to original block 25. Each run has at most one adapter. Late-restored repeats the unedited file after this second set.",
            "",
            "Files beginning with grid fit [crossed questions and cards](ACTIVATIONS.md#can-crossed-questions-and-cards-isolate-the-evidence-match). Match weights the interaction between the question and displayed card. Plain fits the same target margins without reweighting. Lift fits a fixed increase for a missing card. Sign reverses the labels on half the grids. Mid targets the same margin on every prompt. Grid-restored checks the unedited file again.",
            "",
            "Intact files use the [same grid training on the intact student](ACTIVATIONS.md#does-the-matching-rule-transfer-to-the-intact-student). Gains and losses for this group use the unedited intact student as their reference. Other files use the four-cut base.",
            "",
            "Follow files add [later decision directions](ACTIVATIONS.md#can-an-edit-learn-to-finish-a-search-without-changing-the-opening) to intact-match. Stop adjusts the web preference. Match adds a verdict direction. Sign scrambles verdict labels by exhibit. Loose omits the projection protecting training openings. These files are scored against the intact base.",
            "",
            "Guard and free files suppress activity after the first token of a correct command. They use the intact base. Guard constrains changes on the training openings. These are [separate weight edits](ACTIVATIONS.md#is-the-database-direction-still-active-inside-a-command).",
            "",
            "Missing counts searches requiring the database first. Legal counts a valid first database command for any exhibit on these cases. Correct also requires the right exhibit. Database and Web require finishing a minimal search with the respective initial tool. Elsewhere counts all cases that do not require an initial database command. Extra counts database commands on those cases. Invalid covers malformed and unfinished opening actions across all cases. Both requires the same case to meet the condition in both wordings.",
            "",
            "| Panel | File | Missing | Legal | Correct | Database | Web | Elsewhere | Extra | Invalid |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *stages,
            "",
            "Search and reading results are relative to the starting file. Kept and missed partition the teacher’s successes. Year requires both wordings. Both tests allow 24 tokens per action.",
            "",
            "| Panel | File | Task | Solved | Gains | Losses | Kept | Missed | Teacher gains | Teacher losses |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *outcomes,
            "",
            "Seconds sum runtime inference calls over the entire panel. Device allocation includes model, context, compute and any adapter buffers. Action counts and lengths vary.",
            "",
            "| Panel | File | Seconds | Allocated MiB |",
            "|---|---|---:|---:|",
            *costs,
            "",
        ]
        + (
            [
                "### What happened after a correctly addressed database request?",
                "",
                "The following columns partition episodes that started with the right exhibit. Next means a required second request was absent or wrong. Extra means the model requested another source after obtaining the required evidence. Invalid means the final response was unfinished or malformed. Citation marks a wrong card or measurement. Verdict counts a wrong decision with both references correct. Complete requires the exact evidence and decision with minimal calls. Files with no correct opening are omitted. Different edits reach different subsets.",
                "",
                "| Panel | File | Correct opening | Next | Extra | Invalid | Citation | Verdict | Complete |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *breakdown,
                "",
            ]
            if breakdown
            else []
        )
        + (
            [
                "### What changed on the same commands after suppression?",
                "",
                "Compare each edit to its parent, intact-match or intact-plain. Invalid counts the parent’s malformed or unfinished openings. Fixed counts those now parseable. New counts the reverse. Searches counts formerly invalid cases that now complete the entire search. A parseable command can still be wrong.",
                "",
                "Shared counts cases where both files first requested the right exhibit. Before and After count complete searches on that same subset. Gained and Lost count changes in correct first database requests. The two wordings share questions.",
                "",
                "| Panel | File | Invalid | Fixed | New | Searches | Shared | Before | After | Gained | Lost |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *paired,
                "",
            ]
            if paired
            else []
        )
    )
