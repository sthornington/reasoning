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


def evaluate(task, k):
    import rule_joint_report as r

    if k == "base":
        data = read(live.original(task))["data"]
        files = w.trace.inventory(w.BASE)
        raw = (
            live.t.checked(w.BASE, "direct", files)[0]
            if task == "direct"
            else live.year.checked(w.BASE, files)
        )
    else:
        raw, data = live.checked(k, task)
    grouped = {}
    for key, panel in panels(task).items():
        wins = raw[key]["tools" if task == "direct" and key == "first" else "minimal"]
        grouped[key] = counts(panel, data[key]["rows"], wins)
    if task == "direct":
        values = r.categories(task, raw)
        performance = (values["All searches"][1], values["All readings"][1])
    else:
        values = live.year.other.categories(raw)
        performance = (values["Both Search"][1], values["Both Read"][1])
    seconds = sum(data[key]["seconds"] for key in ("first", "second"))
    return grouped, performance, seconds, sum(data["buffers"].values())


def tables(task):
    import rule_joint_report as r

    files = [k for k in (*live.ARMS, *live.LATE) if live.marker(k, task).exists()]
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
    for k in ("base", *files):
        counts_by_panel, results, seconds, mem = evaluate(task, k)
        if k == "base":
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
    for task in live.PANELS:
        a, z, c = tables(task)
        outcomes += a
        stages += z
        costs += c
    if not outcomes:
        return []
    first = files["write4"]
    src = w.trace.inventory(w.BASE)[w.BASE]
    return [
        "### Can a rank-one edit recover the database command?",
        "",
        f"The [write experiment](ACTIVATIONS.md#can-a-rank-one-write-turn-the-readout-into-a-database-request) attaches one adapter to the down projection in original block 15 of cross010. The unchanged base has {src['parameters']:,} stored parameters and {src['bytes']:,} bytes. Each adapter adds {first['parameters']:,} parameters and {first['bytes']:,} bytes. It operates at every position. Write4 is the primary matched fit. Write2 and write8 halve and double its strength. Permuted4 scrambles the training signal, constant4 fits a half-strength target everywhere, and opposite4 reverses the matched write. Restored reloads the original file without an adapter and must reproduce every recorded action.",
        "",
        "Files beginning with late use the [same training rule at the final block](ACTIVATIONS.md#can-the-final-block-use-its-own-activations-to-request-a-card). They read from and write to original block 25. Each run has at most one adapter. Late-restored repeats the unedited file after this second set.",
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
