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


def reference():
    g = s.c.g
    a, _ = g.t.checked("teacher", "direct", keep_reading=True)
    b, _ = g.checked("teacher", "direct")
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
