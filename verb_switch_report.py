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


def report():
    if not any(s.marker(n).exists() for n in s.r.vote.slots.SIZES):
        return []
    teacher, _, reading = reference()
    match, flow, cost = [], [], []
    for n, label in ((24, "2.69B"), (19, "2.39B")):
        if not s.marker(n).exists():
            continue
        scores, data = s.checked(n)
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
        "Each deployment adds 5,040 bytes for the alternative rows to its original GGUF file. Row state measures the host structure including both versions. Generation includes tokenization, weight checks and changes. Timings exclude server startup and MCP calls. The runtime and batching differ from the independent server trials.",
        "",
        "| Size | Timing | Seconds | Row checks and changes ms | CUDA MiB | Row state bytes |",
        "|---|---|---:|---:|---:|---:|",
        *cost,
        "",
    ]
