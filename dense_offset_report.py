"""Publish layer effects and independently checked decisions without prompt data."""

import dense_offset_trial as t
import dense_scale_pairs as pairs
from followups import row
from width_study import read

cut, v, prior = t.cut, t.v, t.prior
m, h = cut.m, t.h


def measurements(probes, reference):
    n, ordered, both, calls, preference, contrast = m.metrics(probes)
    baseline = m.metrics(reference)
    return (
        n,
        ordered,
        both,
        calls,
        f"{preference:+.5f}",
        f"{preference - baseline[4]:+.5f}",
        f"{contrast:+.5f}",
        f"{contrast - baseline[5]:+.5f}",
    )


def discovery(data):
    high, low = data["sites"]
    start = data["start"]
    labels = {high: "chosen", low: "weak"}
    return [
        "### Which layer changes the preference for yes?",
        "",
        "The [layer experiment](ACTIVATIONS.md#where-does-the-transferred-preference-for-one-answer-enter-the-calculation) holds the Conditional layout fixed and starts with Conditional scales. On eight training batches with the right evidence and history supplied, we replace the output of one down projection at every prompt position. The replacement uses the same inputs with Local scales. All replaces the scales throughout the model. Each batch supplies three related verdict pairs and three pairs of stable commands.",
        "",
        "Preference averages YES minus NO logits across both questions. Discrimination is half the difference of those margins in the correct direction. Positive discrimination favors the right change of answer. Ordered counts positive differences. Both requires both correct tokens to lead the full vocabulary. Commands requires the correct leading token in both stable contexts. Shifts compare with Start. We selected the largest signed preference increase and the remaining layer closest to zero. Layer numbers start at zero.",
        "",
        "| Layer | Selection | Pairs | Ordered | Both | Commands | Preference | Shift | Discrimination | Shift |",
        "|---|---|" + "---:|" * 8,
        row("Start", "—", *measurements(start, start)),
        row("All", "—", *measurements(data["end"], start)),
        *(
            row(j, labels.get(j, "—"), *measurements(probes, start))
            for j, probes in enumerate(data["layers"])
        ),
        "",
    ]


def replication():
    rows, costs = [], []
    for k in m.f.CUTS:
        if not cut.marker(k).exists():
            continue
        record = cut.records(k, verify=True)
        for fmt in cut.PRECISIONS:
            results = record["probes"][fmt]
            for arm in (m.C, m.L, *cut.ARMS):
                start = m.L if arm == cut.REVERSE else m.C
                rows.append(
                    row(k, fmt, arm, *measurements(results[arm], results[start]))
                )
        passed = cut.passed(record["probes"])
        for arm in cut.ARMS:
            info = record["files"][arm]
            costs.append(
                row(
                    k,
                    arm,
                    info["layer"],
                    f"{info['fields']:,}",
                    "yes" if passed else "no",
                )
            )
    if not rows:
        return []
    return [
        "### Does the preferred answer shift on held out histories?",
        "",
        "Each row uses six separate batches. Conditional and Local in the Scales column refer to all 26 layers. Chosen and Weak replace one projection with Local scales. Cycle rotates the differences among common groups within each output row of the chosen layer. Reverse starts with Local scales and restores Conditional scales at that layer. Shifts are relative to the starting scales for each change. FP32 repeats the calculation on the same decoded weights and histories.",
        "",
        "| Layout | Precision | Scales | Pairs | Ordered | Both | Commands | Preference | Shift | Discrimination | Shift |",
        "|---|---|---|" + "---:|" * 8,
        *rows,
        "",
        "Fields counts modified Q3_K scale fields relative to the starting file. All other bytes matched. Each file has 2,631,564,288 parameters and occupies 1,258,392,480 bytes. Reopening reproduced the BF16 intervention and removing the interventions restored the original outputs. The prediction is scored once per layout. At both precisions the full transfer must raise preference, the chosen increase must exceed both absolute controls and the reverse change must lower preference. Autonomous decisions are a separate test.",
        "",
        "| Layout | Swap | Layer | Fields | Layout passed preference test |",
        "|---|---|---:|---:|---|",
        *costs,
        "",
    ]


def matched(gold, current, a, b):
    ref = (a | b) & gold
    return (
        len(current),
        len(gold),
        len(gold & current),
        len(gold - current),
        len(current - gold),
        len(current & ref),
        len(ref - current),
        len((current & gold) - ref),
    )


def entries(k, mode, panel):
    for source in m.f.CUTS:
        arm = prior.e.OWN if source == k else prior.e.MOVED
        hits = prior.checked(prior.key(k, arm), mode, inputs=panel)
        yield source, prior.marker(k, arm, mode), hits
    for arm in t.study.ORDER:
        path = t.study.marker(k, arm, mode)
        if path.exists():
            hits = t.study.checked(t.study.key(k, arm), mode, inputs=panel)
            yield arm, path, hits


def deployment(mode, teachers):
    active = [k for k in m.f.CUTS if t.study.marker(k, cut.CHOSEN, mode).exists()]
    if not active:
        return []
    tool = mode == v.TOOLS
    panel = None if tool else h.dataset()
    gold = teachers()[1] if tool else h.checked(h.TEACHER, panel)
    if tool:
        catalog = read(pairs.g.h.x.h.SNAPSHOT)
        paired = {task: pairs.keys(task, catalog) for task in pairs.TESTS}
        skills = tuple(pairs.TESTS)
    else:
        skills = ("unaided", *h.UNAIDED, "evidence", "games")
    rows, costs = [], []
    for k in active:
        data = list(entries(k, mode, panel))
        refs = [x for _, _, x in data[:2]]
        for arm, path, scores in data:
            for task in skills:
                sets = [s[task] for s in (gold, scores, *refs)]
                rows.append(row(k, arm, task, *matched(*sets)))
                if tool:
                    complete = [pairs.paired(paired[task], s) for s in sets]
                    rows.append(row(k, arm, task + " pairs", *matched(*complete)))
            doc = read(path)
            info = doc["data"] if tool else doc
            seconds = (
                sum(info[stage]["seconds"] for stage in ("first", "second"))
                if tool
                else sum(dt for dt, _ in info["calls"])
            )
            costs.append(
                row(k, arm, f"{sum(info['buffers'].values()):,.2f}", f"{seconds:.2f}")
            )
    return [
        "### Did the layer swap help independent tool decisions?"
        if tool
        else "### Did the layer swap preserve independent reasoning?",
        "",
        "The two starting files for each layout differ in the source of the scale changes. Kept, Missed and Extra compare with the 120B teacher. Reference successes are teacher wins solved by either starting file. Preserved and Lost count those same cases, and New counts teacher successes neither starting file solved. Reopen runs must exactly replay the corresponding starting model.",
        "",
        "Students have 24 tokens per action. The teacher has up to 768. The 192 searches and 48 readings form 96 and 24 pairs requiring opposite decisions based on the same evidence."
        if tool
        else "Each model has 768 tokens per turn. Unaided covers 96 pairs across six skills. Evidence covers 16 pairs and games covers 24 interactive trials.",
        "",
        "| Layout | Scales | Test | Solved | Teacher | Kept | Missed | Extra | Preserved | Lost | New |",
        "|---|---|---|" + "---:|" * 8,
        *rows,
        "",
        "Runtime buffers and generation time for one run on this panel follow.",
        "",
        "| Layout | Scales | MiB | Seconds |",
        "|---|---|---:|---:|",
        *costs,
        "",
    ]


def report(teachers):
    if not m.DONE.exists():
        return []
    return [
        *discovery(m.records()),
        *replication(),
        *deployment(v.TOOLS, teachers),
        *deployment(v.THINK, teachers),
    ]
