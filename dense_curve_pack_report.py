"""Report the same-byte 2.20B exports and gains and losses against both references."""

import dense_curve_trial as exp
from followups import row

pack = exp.pack
START = "**Can the nonlinear response guide the choice of a physical 2.20B file?**"


def qualify(scores):
    joint = scores[pack.JOINT]
    return (
        all(
            len(joint[key]) > len(scores[other][key])
            for other in (pack.STANDARD, pack.RANDOM)
            for key in ("solved", "conflict")
        )
        and not (scores[pack.STANDARD]["solved"] - joint["solved"])
        and len(joint["solved"]) > len(scores[pack.ORDINARY]["solved"])
    )


def compare(before, after):
    return [len(after - before), len(before - after)]


def costs(k, cfg, data):
    cost = sum(data["buffers"].values())
    return [
        row(
            k,
            tag,
            cfg["parameters"],
            cfg["bytes"],
            f"{cost:.2f}",
            x["tokens"],
            f"{x['seconds']:.2f}",
        )
        for tag, x in data["trials"].items()
    ]


def report():
    if not pack.DONE.is_file():
        return []
    recs = pack.checked()
    layout = []
    for k in pack.ARMS:
        rec = recs[k]
        identical = [
            s
            for s in pack.ARMS
            if s != k and all(recs[s][v] == rec[v] for v in ("model", "adapter"))
        ]
        layout.append(
            row(
                k,
                rec["parameters"],
                rec["bytes"],
                *(f"{x:.5f}" for x in rec["loss"]),
                ", ".join(identical) or "—",
            )
        )
    lines = [
        START
        + " [Test all 75,582 last-layer block choices](ACTIVATIONS.md#does-protecting-the-nonlinear-response-improve-an-actual-220b-file). Ordinary minimizes relative squared reconstruction error at the normal response. Curve minimizes it at the second difference. Joint minimizes the mean and is the primary test. Standard keeps the original narrow blocks. All five smaller files use the same earlier layers and the same weight format. The estimates below use only the 128 fitting histories. They measure reconstruction on the larger file’s inputs.",
        "",
        "| Selection | Parameters | Bytes | Ordinary error | Curve error | Identical to |",
        "|---|---:|---:|---:|---:|---|",
        *layout,
        "",
    ]
    if not exp.marker(pack.STANDARD).exists():
        return lines
    values = {}
    runtime = []
    for arm in (exp.TEACHER, exp.PARENT, *exp.ORDER):
        if not exp.marker(arm).exists():
            continue
        cfg, data, scores = exp.checked(arm)
        if arm == exp.TEACHER:
            for tag in ("24", "768"):
                values["120B " + tag] = scores[tag]
        else:
            values[arm] = scores[exp.runner.e.ORDERS[0]]
            runtime.extend(costs(arm, cfg, data))
    stats = []
    for k, h in values.items():
        base = values[pack.STANDARD]["solved"]
        done = h["solved"]
        stats.append(
            row(
                k,
                len(h["valid"]),
                len(h["correct"]),
                len(h["cited"]),
                len(done),
                len(h["conflict"]),
                len(h["groups"]),
                *compare(base, done),
                *(
                    len(values[key]["solved"] - done)
                    for key in (exp.PARENT, "120B 24", "120B 768")
                ),
            )
        )
    status = "Full comparison and rollback pending."
    if all(k in values for k in exp.ORDER):
        status = "The original narrow selection replayed exactly. " + (
            "Joint passed the panel criterion."
            if qualify(values)
            else "Joint failed the panel criterion."
        )
    return [
        *lines,
        "Free responses use 24 tokens for each student. The table scores 384 held-out questions. Correct requires the verdict, Cited requires both citations, and Solved requires both. Conflict requires both correct replies as the card switches on 96 conflicting pairs. Groups requires all 32 replies at one station. Gains and losses compare solved questions to Standard. The three missed counts are lost successes of the 2.63B parent and the teacher at 24 and 768 tokens. "
        + status,
        "",
        "| File | Valid | Correct | Cited | Solved | Conflict | Groups | Gained | Lost | Missed parent | Missed 24 | Missed 768 |",
        "|---|" + "---:|" * 11,
        *stats,
        "",
        "Bytes include the adapter. Buffers sum reported model, adapter, cache and compute allocations. Time and token totals cover all 768 prompts per pass on the GB10.",
        "",
        "| File | Order | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|" + "---:|" * 5,
        *runtime,
        "",
    ]
