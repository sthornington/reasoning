"""Track whole trajectories and distinguish useful requests from redundant calls."""

import verb_switch as s
from followups import row


def routes(doc, score):
    panels = {"first": s.c.g.t.task.panel(), "second": s.c.g.panel()}
    wins, _, reads = score
    calls, _, stages = s.r.vote.slots.transfer.action_paths(panels, doc, wins, reads)
    if len(stages) != 7 or sum(stages) != 192 or stages[-1] != len(wins):
        raise ValueError("Wrong number of independent searches")
    return [calls[1], *stages, calls[3]]


def reference(mode="direct"):
    g = s.c.g
    a, _ = g.t.checked("teacher", mode, keep_reading=True)
    b, _ = g.checked("teacher", mode)
    return s.r.vote.slots.transfer.combined({"first": a, "second": b})


def differences(label, data, scores, teacher, reading):
    transfer = s.r.vote.slots.transfer
    before, _, old = scores["00"]
    after, _, new = scores["10"]
    panels = {"first": s.c.g.t.task.panel(), "second": s.c.g.panel()}
    _, months, _ = transfer.action_paths(panels, data["trials"]["00"], before, old)
    values = []
    for metric, a, b in (
        ("Search", before, after),
        ("Teacher search", teacher & before, teacher & after),
        ("Teacher reading", reading & old, reading & new),
    ):
        summary = transfer.compare_paths(b, a, months)
        by_catalog = []
        for k in panels:
            by_catalog.extend(
                [sum(v[0] == k for v in b - a), sum(v[0] == k for v in a - b)]
            )
        if sum(by_catalog[::2]) != summary[1] or sum(by_catalog[1::2]) != summary[2]:
            raise ValueError("Wrong catalog comparison")
        values.append(row(label, metric, *summary, *by_catalog))
    return values


def report():
    if not any(s.marker(n).exists() for n in s.r.vote.slots.SIZES):
        return []
    teacher, _, reading = reference()
    match, flow, cost, delta = [], [], [], []
    for n, label in ((24, "2.69B"), (19, "2.39B")):
        if not s.marker(n).exists():
            continue
        scores, data = s.checked(n)
        delta.extend(differences(label, data, scores, teacher, reading))
        for mode, title in s.MODES.items():
            wins, pairs, reads = scores[mode]
            parent, _, control = scores["00"]
            doc = data["trials"][mode]
            match.append(
                row(
                    label,
                    title,
                    len(wins),
                    len(pairs),
                    len(wins & teacher),
                    len(teacher - wins),
                    len(teacher & (wins - parent)),
                    len(teacher & (parent - wins)),
                    len(reads),
                    len(reads & reading),
                    len(reading - reads),
                    len(reading & (reads - control)),
                    len(reading & (control - reads)),
                )
            )
            flow.append(row(label, title, *routes(doc, scores[mode])))
            cost.append(
                row(
                    label,
                    title,
                    f"{sum(a['seconds'] for a in doc.values()):.2f}",
                    f"{1000 * sum(a['switch'] for a in doc.values()):.2f}",
                    f"{sum(data['buffers'].values()):,.2f}",
                    data["state"],
                )
            )
    return [
        "### Does switching off the request edit prevent unnecessary lookups?",
        "",
        "The [turn experiment](ACTIVATIONS.md#does-restoring-the-old-rows-after-one-turn-prevent-repeated-searches) runs one file through both MCP catalogs. Only the turn number controls the two rows. First turn uses the matched rows to begin each episode, then restores the original. Later turns reverses that schedule. Each opening must reproduce the corresponding constant schedule token for token. The final replay must reproduce every original response across all turns.",
        "",
        f"The 120B teacher solved {len(teacher)} of 192 searches and {len(reading)} of 48 readings at 24 tokens per turn. Pairs count successful searches under both directions. The retained, missed, gained and lost columns apply to teacher successes. Gains and losses compare to Original at the same width in this runner.",
        "",
        "| Size | Timing | Searches | Pairs | Kept | Missed | Gained | Lost | Read | Kept | Missed | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *match,
        "",
        "Right start requires the exact first request. The next seven columns partition the 192 searches at the first failure. Extra means that all required evidence was gathered before a new request. Repeat means that a different second request was needed. Last counts unnecessary calls on the 48 reading controls.",
        "",
        "| Size | Timing | Right start | First | Repeat | Second | Extra | Invalid | Wrong answer | Win | Last |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *flow,
        "",
        "First turn against Original. Positive and negative count months with a net gain or loss. The descriptive 95% interval resamples the twelve target months, keeping both directions and catalogs together. The examples share wording and the catalogs have been used to investigate earlier edits.",
        "",
        "| Size | Task | Both | Gained | Lost | Net | Positive | Negative | Interval | First gained | First lost | Second gained | Second lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
        *delta,
        "",
        "Each deployment adds 5,040 bytes for the alternative rows to its original GGUF file. Row state measures the host structure including both versions. Generation includes tokenization, weight checks and changes. Timings exclude server startup and MCP calls. The runtime and batching differ from the independent server trials.",
        "",
        "| Size | Timing | Seconds | Row checks and changes ms | CUDA MiB | Row state bytes |",
        "|---|---|---:|---:|---:|---:|",
        *cost,
        "",
        *control_rows(teacher, reading),
        *source_report(),
    ]


def control_rows(teacher, reading):
    records = []
    for n, label in ((24, "2.69B"), (19, "2.39B")):
        for method in ("pooled", "reversed"):
            if not s.marker(n, method).exists():
                continue
            control, other = s.checked(n, method)
            if not s.marker(n).exists():
                continue
            treatment, main = s.checked(n)
            different = 0
            for catalog in ("first", "second"):
                prior = main["trials"]["00"][catalog]["rows"]
                replay = other["trials"]["00"][catalog]["rows"]
                for a, b in zip(prior, replay, strict=True):
                    if a["uid"] != b["uid"]:
                        raise ValueError("Timings used different questions")
                    different += a["actions"] != b["actions"]
            for mode, name in s.MODES.items():
                for skill, ref, idx in (
                    ("Search", teacher, 0),
                    ("Reading", reading, 2),
                ):
                    a = ref & treatment[mode][idx]
                    b = ref & control[mode][idx]
                    records.append(
                        row(
                            label,
                            method,
                            name if mode != "11" else "Every turn",
                            skill,
                            different,
                            len(a),
                            len(b),
                            len(a & b),
                            len(a - b),
                            len(b - a),
                        )
                    )
    if not records:
        return []
    return [
        "### Does the evidence contrast matter on the first turn?",
        "",
        "The [timing controls](ACTIVATIONS.md#does-the-first-turn-benefit-require-the-evidence-contrast) use the same schedules with averaged or exchanged training targets. Replay counts questions where the unedited model's action records changed across processes, including changes in response length. All other counts are on teacher successes. Gained and lost compare the matched edit against that control under identical timing.",
        "",
        "| Size | Control | Timing | Task | Replay /240 | Matched | Control | Both | Gained | Lost |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *records,
        "",
    ]


def by_source(queries, direct, thinking, data, scores):
    e = s.c.g.e
    totals = {k: [0] * 8 for k in e.NEEDS}
    seen = set()
    for label, qs in queries.items():
        for q, r in zip(qs, data[label]["rows"], strict=True):
            uid = (label, q["name"], q["condition"], q["above"])
            if uid in seen or q["uid"] != r["uid"]:
                raise ValueError("Changed search cohort")
            seen.add(uid)
            needed = e.NEEDS[q["need"]]
            first = r["actions"][0][:2]
            hit = (
                (first == [needed[0], e.keys(q)[needed[0]]])
                if needed
                else first[0] == "answer"
            )
            solved = uid in scores
            if solved and not hit:
                raise ValueError("Successful search lacks required opening")
            values = (
                1,
                hit,
                solved,
                uid in direct,
                solved and uid in direct,
                uid in thinking,
                solved and uid in thinking,
                not solved and uid in thinking,
            )
            totals[q["need"]] = [
                a + b for a, b in zip(totals[q["need"]], values, strict=True)
            ]
    if not (direct | thinking | scores) <= seen:
        raise ValueError("Unmatched task")
    return totals


def source_report():
    g = s.c.g
    if not (
        s.marker(24).exists()
        and g.t.task.marker("teacher", "deliberating").exists()
        and g.marker("teacher", "deliberating").exists()
    ):
        return []
    panels = {"first": g.t.task.panel(), "second": g.panel()}
    a, _, b = reference()
    x, _, y = reference("deliberating")
    records = []
    names = {
        "both": "Card then web",
        "catalog": "Card only",
        "web": "Web only",
        "read": "Reading",
    }
    for n, label in ((24, "2.69B"), (19, "2.39B")):
        for method in s.r.METHODS:
            if not s.marker(n, method).exists():
                continue
            scores, data = s.checked(n, method)
            for mode in ("00", "10") if method == "matched" else ("10",):
                wins, _, reads = scores[mode]
                counts = by_source(
                    panels, a | b, x | y, data["trials"][mode], wins | reads
                )
                for need, name in names.items():
                    records.append(
                        row(
                            label,
                            "Original" if mode == "00" else method.capitalize(),
                            name,
                            *counts[need],
                        )
                    )
    return [
        "### Can the model choose the right source when it needs two lookups?",
        "",
        "These are the two earlier catalogs. The student has 24 tokens per turn in every row. The edits run on its opening turn only. Start requires the exact first lookup or a well-formed answer on readings. Solved requires the exact result after only the necessary calls in order. Card only means that the needed web record was supplied. Web only means that the needed card was supplied.",
        "",
        "Teacher columns show the same 120B model under direct and deliberating settings. Only the direct test matches the student budget. Kept counts successes shared with that teacher. Missed counts the deliberating teacher’s successes lost by the short student.",
        "",
        "| Size | Edit | Needs | Cases | Start | Solved | Teacher 24 | Kept | Teacher 768 | Kept | Missed |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *records,
        "",
    ]
