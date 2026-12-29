"""Compare like-for-like timed and constant runs in the same loaded process."""

import rule_timed as t
from followups import row
from rule_structure_report import interval


def change(before, after):
    delta = [
        sum((i in after) - (i in before) for i in range(j, j + 6))
        for j in range(0, 72, 6)
    ]
    return len(after - before), len(before - after), interval(delta)


def overlap(brief, long, original, edited):
    if not (brief | long | original | edited) <= set(range(72)):
        raise ValueError("Unknown pair")
    return [
        len(brief),
        len(long),
        len(long - brief),
        len(brief - long),
        len(original & long),
        len(edited & long),
        len(long - edited),
        *change(original & long, edited & long),
        len(edited & (long - brief)),
        len(edited - long),
    ]


def report():
    if not t.DONE.exists():
        return []
    from signed_transfer import answers

    data = t.checked()
    files = data["modes"]
    cfg = t.read(t.DONE)["config"]
    timing, results, control, paired, longer = [], [], [], [], []
    for k, name in t.MODES.items():
        v = files[k]
        timing.append(
            row(
                name,
                v["tokens"],
                f"{v['seconds']:.3f}",
                f"{v['switch'] * 1000:.2f}",
                v["state"],
            )
        )
        scores = v["scores"]
        control.append(
            row(
                name,
                *(
                    scores[tag].count("correct")
                    for tag in ("logic", "riddle", "Verdict", "Requests", "Other")
                ),
            )
        )
    for panel, b in t.PANELS.items():
        teacher = None
        if b.marker("teacher", 24).exists():
            teacher = answers(b.questions(), b.checked("teacher", 24)[0]["rows"])
        target = t.e.pairs(files["10"]["scores"][panel])
        if teacher is not None and b.marker("teacher", 768).exists():
            records = b.checked("teacher", 768)[0]["rows"]
            long = answers(b.questions(), records)
            original = t.e.pairs(files["00"]["scores"][panel])
            longer.append(
                row(
                    panel,
                    *overlap(teacher, long, original, target),
                    sum(v["correct"] for v in records),
                    sum(not v["done"] for v in records),
                    sum(v["length"] for v in records),
                )
            )
        for k, name in t.MODES.items():
            flags = files[k]["scores"][panel]
            current = t.e.pairs(flags)
            kept = (
                ["–"] * 2
                if teacher is None
                else [len(teacher & current), len(teacher - current)]
            )
            results.append(
                row(
                    panel,
                    name,
                    flags.count("correct"),
                    flags.count("extra"),
                    flags.count("timeout"),
                    len(current),
                    *kept,
                )
            )
            if k != "10":
                paired.append(row(panel, name, *change(current, target)))
    return [
        "### Can one model change the gain at the first token?",
        "",
        f"The [timed intervention](ACTIVATIONS.md#can-one-model-amplify-just-the-first-choice) used one file with {cfg['parameters']:,} parameters and {cfg['bytes']:,} bytes. All modes ran in one process. First only doubles 24 clue rows for prompt processing and restores the original before the next prediction. Later only reverses this schedule. The first tokens matched the corresponding constant run exactly. Resetting the file in memory reproduced every original token.",
        "",
        "Each of the four panels has 144 questions in 72 pairs. The fourth panel was reserved for this new test. Right requires an exact answer. Extra counts a completed reply with the right beginning and extra text. Teacher counts compare only with the 120B teacher at the same 24-token limit when available.",
        "",
        "| Panel | Timing | Right | Extra | Timeout | Pairs | Teacher kept | Teacher missed |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        "Gains and losses for First only against each alternative count whole pairs. Intervals resample the twelve name groups per panel.",
        "",
        "| Panel | Reference | Gained | Lost | Net 95% interval |",
        "|---|---|---:|---:|---:|",
        *paired,
        "",
        "Individual short answers on the earlier rule tests and the 60 teacher checks use the same schedule without a task selector. Requests require the entire reference command. Other covers logic and letter tasks. These are single replies.",
        "",
        "| Timing | Logic /48 | Riddles /48 | Verdict /12 | Requests /24 | Other /24 |",
        "|---|---:|---:|---:|---:|---:|",
        *control,
        "",
        f"Each timing covers 732 prompts after warmup in batches of twelve. Durations include greedy selection, cache clearing and changing the rows. They exclude loading, detokenization and verification. The switching time is included in the total. The fixed run order and variable length make these single timings descriptive. CUDA buffers total {sum(data['buffers'].values()):,.2f} MiB. Extra bytes count the host structure that holds both sets of rows and indices.",
        "",
        "| Timing | Tokens | Seconds | Switching ms | Extra bytes |",
        "|---|---:|---:|---:|---:|",
        *timing,
        "",
        *long_reference(longer),
    ]


def long_reference(rows):
    if not rows:
        return []
    return [
        "### Which of the thinking teacher’s successes fit in a short student reply?",
        "",
        "This diagnostic compares unequal budgets. The 120B teacher can write out its work at 768 tokens. Both student runs use 24 tokens without a work field. Each pair needs two correct replies under opposite instructions. The first four numbers compare the teacher with itself. Original and Edited count its long-budget successes that the short student also solved. Gains, losses and the 95% interval use only those teacher successes, resampling twelve name groups per panel.",
        "",
        "Long only kept counts successes where the teacher failed at 24 tokens and the edited student succeeded. Outside counts edited successes the teacher missed at 768. Right, unfinished and tokens cover the teacher’s 144 individual long-budget replies. Only the fourth panel was new for the student edit. Shared successes do not establish a shared reasoning process.",
        "",
        "| Panel | Teacher 24 | Teacher 768 | Long only | Short only | Original | Edited | Missed | Gained | Lost | Net interval | Long only kept | Outside | Right | Unfinished | Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
