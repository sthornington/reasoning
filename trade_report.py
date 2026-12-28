"""Report attempted exchanges, post-export divergence and behavior on each task."""

import random
from functools import lru_cache

import block_trade as z
from followups import row
from width_study import read

t = z.t
ARMS = ("Local", "Gradient", "Control")


def grouped_indices(rng):
    # 16 pairs in 8 strata measured twice. Six exhibits each occur six times.
    pairs = [i // 2 * 2 + rng.randrange(2) for i in range(16)]
    topics = [rng.randrange(6) for i in range(6)]
    return [
        offset + 2 * i + side for offset in (0, 32) for i in pairs for side in (0, 1)
    ] + [
        offset + 2 * i + side
        for offset in (64, 76, 88)
        for i in topics
        for side in (0, 1)
    ]


def interval(a, b, draws=2000):
    if len(a) != 100 or len(b) != 100:
        raise ValueError("Expected all the decision positions")
    difference = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(z.SEED)
    samples = sorted(
        z.average([difference[i] for i in grouped_indices(rng)]) for _ in range(draws)
    )
    return [
        f"{z.average(difference):+.5f}",
        f"{samples[int(0.025 * draws) - 1]:+.5f} to {samples[int(0.975 * draws) - 1]:+.5f}",
    ]


def net(a, b):
    return sum(len(set(x) - set(y)) for x, y in zip(a, b, strict=True))


def trials(history, desc):
    tests = []
    for i, rounds in enumerate(history):
        for name, s in zip(ARMS[1:], rounds, strict=True):
            values = s["values"]
            forecasts = (
                [-sum(m[0] for m in s["moves"][:size]) for size in z.SIZES]
                if name == "Gradient" and not z.contrast.parents(desc[1])
                else None
            )
            tests.append(
                row(
                    *desc,
                    i + 1,
                    name,
                    f"{values[0]:.5f}",
                    *(f"{v:+.5f}" for v in forecasts) if forecasts else ("–",) * 3,
                    *(f"{values[0] - v:+.5f}" for v in values[1:]),
                    s["chosen"],
                )
            )
    return tests


@lru_cache(maxsize=4)
def internal(n, teacher, signature):
    cfg = z.config(n, teacher)
    doc = read(z.marker(n, teacher))
    if signature != doc["digest"]:
        raise ValueError("Changed calibration")
    details = z.verify(n, teacher, doc, cfg)
    desc = (t.WIDTHS[n], teacher)
    history = doc["data"]["history"]
    stats = []
    comparisons = []
    ids = [z.w.pg.base(n), *z.keys(n, teacher)]
    for name, k in zip(ARMS, ids, strict=True):
        item = details[k]
        held = item["physical"][1]
        stats.append(
            row(
                *desc,
                name,
                net(item["drop"], details[ids[0]]["drop"]),
                *(
                    f"{z.average(v):.5f}"
                    for v in [
                        item["masked"][0],
                        item["physical"][0],
                        item["masked"][1],
                        held,
                        held[:32],
                        held[32:64],
                        held[64:],
                    ]
                ),
            )
        )
    for i in (0, 2):
        comparisons.append(
            row(
                *desc,
                ARMS[i],
                *interval(
                    details[ids[i]]["physical"][1], details[ids[1]]["physical"][1]
                ),
            )
        )
    return stats, comparisons, trials(history, desc)


def behavior(n, teacher):
    import gate_trial as gate
    import writer_unaided as ua

    titles = (t.WIDTHS[n], teacher)
    tasks = []
    budget = []
    base, *edits = [z.w.pg.base(n), *z.keys(n, teacher)]
    for mode in ("direct", "deliberating"):
        available = [k for k in (base, *edits) if gate.marker(k, mode).exists()]
        if not set(available).intersection(edits):
            continue
        ref = gate.checked("teacher", mode)[0]
        for k in available:
            result, cost = gate.checked(k, mode)
            for metric in ("minimal", "reading", "pairs"):
                for control in (base, edits[1]):
                    if control not in available or control == k or k != edits[0]:
                        continue
                    previous = gate.checked(control, mode)[0]
                    tasks.append(
                        row(
                            *titles,
                            f"Tools {gate.t.MODE[mode]}",
                            t.FILES[control],
                            metric,
                            *ua.compare(ref[metric], previous[metric], result[metric]),
                        )
                    )
            budget.append(
                row(
                    *titles,
                    f"Tools {gate.t.MODE[mode]}",
                    t.FILES[k],
                    f"{t.path(k).stat().st_size:,}",
                    f"{sum(cost['buffers'].values()):,.1f}",
                    f"{cost['seconds']:.1f}",
                )
            )
    for tag, bench in ua.PANELS.items():
        available = [k for k in (base, *edits) if bench.marker(k).exists()]
        if not set(available).intersection(edits):
            continue
        ref = ua.unpack(ua.checked("teacher", tag))
        book = {}
        for k in available:
            x = ua.summary(read(bench.marker(k)), bench.spec(k), tag)
            book[k] = ua.unpack(x)
            budget.append(
                row(
                    *titles,
                    tag.capitalize(),
                    t.FILES[k],
                    f"{t.path(k).stat().st_size:,}",
                    f"{x['buffers']:,.1f}",
                    f"{x['seconds']:.1f}",
                )
            )
        if edits[0] in book:
            for control in (base, edits[1]):
                if control in book:
                    for metric in ref:
                        tasks.append(
                            row(
                                *titles,
                                tag.capitalize(),
                                t.FILES[control],
                                metric,
                                *ua.compare(
                                    ref[metric],
                                    book[control][metric],
                                    book[edits[0]][metric],
                                ),
                            )
                        )
    return tasks, budget


def report():
    stats, tests, steps, tasks, costs = [], [], [], [], []
    for n in t.WIDTHS:
        for teacher in z.GUIDES:
            file = z.marker(n, teacher)
            if not file.exists():
                continue
            a, b, c = internal(n, teacher, read(file)["digest"])
            stats += a
            tests += b
            steps += c
            d, f = behavior(n, teacher)
            tasks += d
            costs += f
    if not stats:
        return []
    lines = [
        "### Can measured block exchanges transfer a teacher's decisions at fixed width?",
        "",
        "We [swap blocks](ACTIVATIONS.md#can-measured-block-exchanges-transfer-a-teachers-decisions-at-fixed-width) to reduce next-token divergence from the selected targets. Plain 8B and 14B rows use the named teacher throughout. Matched and pooled rows replace its tool targets with the indicated distribution of first actions from 120B demonstrations. Compare these losses only within a guide because their target distributions have different entropies. Local is the starting physical cut. Gradient follows the loss derivatives. Control chooses random blocks in the same layers. Net counts new blocks in the final file. We test masks in the wide network and then reload the packed slices. Lower scores mean closer predictions. Work, answer and tool columns break down the reloaded check score.",
        "",
        "| Width | Teacher | Method | Net | Fit masked | Fit file | Check masked | Check file | Work | Answer | Tool |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *stats,
        "",
        "The check positions were withheld from choosing exchanges. They had already informed the local cut. Positive gains favor the gradient file. Descriptive 95% intervals resample reasoning pairs within skill and difficulty and whole tool exhibits. The same selection is used for both compared files.",
        "",
        "| Width | Teacher | Compared with | Check gain | 95% interval |",
        "|---|---|---|---:|---:|",
        *tests,
        "",
        "Each round considers three sizes. Predicted reductions use the derivative at the start of the round. Contrast proposals optimize a different quantity so their predicted reductions are omitted. Measured reductions use complete new forward passes on the same 100 positions. Zero in the last column means every exchange was rejected.",
        "",
        "| Width | Teacher | Round | Method | Before | Predict 1 | Predict 4 | Predict 8 | Actual 1 | Actual 4 | Actual 8 | Accepted |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *steps,
        "",
    ]
    if costs:
        lines += [
            "We measured the actual model file with no adapter. Memory sums runtime buffers. Seconds cover batched generation including interactive play on the reasoning panels.",
            "",
            "| Width | Training teacher | Panel | File | Bytes | MiB | Seconds |",
            "|---|---|---|---|---:|---:|---:|",
            *costs,
            "",
        ]
    if tasks:
        lines += [
            "Here the reference is the 120B teacher. Student counts all successes by the gradient file. Kept and missed partition the reference successes. Gained and lost compare the same reference successes with the indicated control.",
            "",
            "| Width | Training teacher | Panel | Compared with | Task | Reference | Student | Kept | Missed | Gained | Lost |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
            *tasks,
            "",
        ]
    return lines + z.actions.report() + z.contrast.report()
