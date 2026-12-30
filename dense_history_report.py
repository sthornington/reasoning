"""Aggregate the history intervention and independent deployments."""

import math
from statistics import mean

import dense_history_trial as t
import dense_offset_trial as offset
import dense_scale_pairs as pairs
from followups import row
from width_study import read

f, v, h = t.fit, t.v, t.h


def spread(probes):
    squares = []
    all_three = 0
    for z, hits, _ in probes:
        averages = [-(z[i] + z[i + 1]) / 2 for i in (0, 2, 4)]
        base = mean(averages)
        squares.extend((x - base) ** 2 for x in averages)
        all_three += all(hits[:6])
    return math.sqrt(mean(squares)), all_three


def solved(probes, first):
    return {
        (j, i)
        for j, (_, hits, _) in enumerate(probes)
        for i in range(first, first + 6, 2)
        if hits[i] and hits[i + 1]
    }


def probes():
    rows, checks = [], []
    for k in f.f.CUTS:
        if not f.marker(k).exists():
            continue
        data = f.records(k, verify=True)
        stats = data["stats"]
        scores = data["scores"]
        before = solved(scores[f.BASE], 0)
        commands = solved(scores[f.BASE], 6)
        for arm in (f.BASE, f.INDEX, *f.ARMS):
            probes = scores[arm]
            rms, complete = spread(probes)
            n, ordered, both, calls, _, difference = f.m.metrics(probes)
            pairs_now = solved(probes, 0)
            if both != len(pairs_now) or calls != len(solved(probes, 6)):
                raise ValueError("Missing paired scores")
            rows.append(
                row(
                    k,
                    arm,
                    n,
                    ordered,
                    both,
                    len(pairs_now - before),
                    len(before - pairs_now),
                    complete,
                    calls,
                    len(commands - solved(probes, 6)),
                    f"{rms:.5f}",
                    f"{difference:+.5f}",
                )
            )
        checks.append(
            row(
                k,
                stats["protected"],
                stats["rank"],
                f"{stats['fraction']:.4f}",
                f"{stats['saved_error']:.2e}",
                f"{stats['saved_leak']:.2e}",
                *(f"{x:.5f}" for x in stats["norms"]),
                f"{f.m.p.SIZE + data['files'][f.REMOVE]['bytes']:,}",
            )
        )
    if not rows:
        return []
    return [
        "### Can a rank two change remove an effect of the evidence history?",
        "",
        "Both layouts start with Conditional scales. The [rank two change](ACTIVATIONS.md#can-a-rank-two-edit-separate-the-evidence-history-from-the-decision) uses the input to the last down projection to predict and subtract an average residual difference between three ways of obtaining the same evidence. Add reverses that change. Cycle assigns each output difference to another history. Indexed subtracts the known history mean at the verdict position using the setting label. Only Indexed requires this extra information.",
        "",
        "The check uses six batches with three opposite verdict pairs and three stable command pairs in each. Ordered measures the direction of the change in scores. Both requires both correct tokens to win across the vocabulary. All three counts batches with all three verdict pairs right. Missed calls counts losses among starting command pairs. Spread is the root mean square variation of the average YES preference across the three settings within a batch. Discrimination is the mean half difference between the margin on the yes and no sides.",
        "",
        "| Layout | Change | Pairs | Ordered | Both | Gained | Lost | All three | Commands | Missed calls | Spread | Discrimination |",
        "|---|---|" + "---:|" * 10,
        *rows,
        "",
        "Each saved edit adds 17,920 parameters. Bytes includes the base file and Remove adapter. Inputs counts the calibration constraints, Rank the dimension of their span, and Remaining the fraction of the input contrast matrix norm outside it. Error and Leakage give the largest absolute deviation from the intended unit and zero responses in the stored input factors. The last three norms are the Frobenius norms of the effective weight changes. Reloading reproduced the measured results. Removing each edit restored the original outputs.",
        "",
        "| Layout | Inputs | Rank | Remaining | Error | Leakage | Remove norm | Add norm | Cycle norm | Bytes |",
        "|---|" + "---:|" * 9,
        *checks,
        "",
    ]


def entries(k, mode, panel):
    arm = t.original(k)
    yield (
        f.BASE,
        t.t.marker(k, arm, mode),
        t.t.checked(t.t.key(k, arm), mode, inputs=panel),
    )
    for arm in t.ORDER:
        path = t.marker(k, arm, mode)
        if path.exists():
            yield arm, path, t.checked(t.key(k, arm), mode, inputs=panel)


def origins(before, after, swap):
    if not before.keys() == after.keys() == swap.keys():
        raise ValueError("Inconsistent trajectory sets")
    new = [i for i in before if before[i] != "both" and after[i] == "both"]
    return (
        len(new),
        *(
            sum(before[i] == label for i in new)
            for label in ("no", "yes", "reversed", "one", "neither")
        ),
        sum(swap[i] == "both" for i in new),
    )


def direction(panels, catalog, keys):
    high = {
        i
        for i, pair in panels.items()
        if pairs.g.e.target(pair[True], catalog) == "YES"
    }
    if not keys <= panels.keys() or 2 * len(high) != len(panels):
        raise ValueError("Expected balanced comparisons")
    return len(keys & high), len(keys - high), len({i[1][0] for i in keys})


def deployment(mode, teachers):
    active = [k for k in f.f.CUTS if t.marker(k, f.REMOVE, mode).exists()]
    if not active:
        return []
    tools = mode == v.TOOLS
    if tools:
        panel = None
        gold = teachers()[1]
        catalog = read(pairs.g.h.x.h.SNAPSHOT)
        matched = {task: pairs.keys(task, catalog) for task in pairs.TESTS}
        tasks = tuple(pairs.TESTS)
    else:
        panel = h.dataset()
        gold = h.checked(h.TEACHER, panel)
        tasks = ("unaided", *h.UNAIDED, "evidence", "games")
    rows, costs, traces, sides = [], [], [], []
    if tools:
        panel_search = matched["search"]
        teacher_pairs = pairs.paired(panel_search, gold["search"])
        sides.append(
            row("120B", "teacher", *direction(panel_search, catalog, teacher_pairs))
        )
    for k in active:
        if tools:
            layer = offset.cut.CHOSEN
            case = offset.study.key(k, layer)
            swap = pairs.reconcile(
                offset.study.marker(k, layer, mode),
                catalog,
                matched,
                offset.study.checked(case, mode, inputs=None),
            )
            layer_pairs = {i for i, value in swap["search"].items() if value == "both"}
            sides.append(
                row(k, "layer 25", *direction(panel_search, catalog, layer_pairs))
            )
        for arm, path, scores in entries(k, mode, panel):
            if arm == f.BASE:
                start = scores
            if tools:
                result = pairs.reconcile(path, catalog, matched, scores)
                wins = pairs.paired(panel_search, scores["search"])
                sides.append(row(k, arm, *direction(panel_search, catalog, wins)))
                if arm == f.BASE:
                    initial = result
                else:
                    for task in tasks:
                        traces.append(
                            row(
                                k,
                                arm,
                                task,
                                *origins(initial[task], result[task], swap[task]),
                            )
                        )
            for task in tasks:
                for paired in (False, True) if tools else (False,):
                    sets = [res[task] for res in (scores, start, gold)]
                    hits, before, ref = (
                        [pairs.paired(matched[task], s) for s in sets]
                        if paired
                        else sets
                    )
                    rows.append(
                        row(
                            k,
                            arm,
                            task + (" pairs" if paired else ""),
                            len(hits),
                            len(ref),
                            len(hits & ref),
                            len(ref - hits),
                            len(hits - ref),
                            len(ref & (hits - before)),
                            len(ref & (before - hits)),
                        )
                    )
            doc = read(path)
            info = doc["data"] if tools else doc
            seconds = (
                sum(info[j]["seconds"] for j in ("first", "second"))
                if tools
                else sum(dt for dt, _ in info["calls"])
            )
            costs.append(
                row(k, arm, f"{sum(info['buffers'].values()):,.2f}", f"{seconds:.2f}")
            )
    return [
        "### Did removing the history effect preserve searches?"
        if tools
        else "### Did removing the history effect preserve reasoning?",
        "",
        "Each student has 24 tokens per action and the 120B teacher has up to 768. The 192 searches form 96 opposite-question pairs and the 48 readings form 24 pairs."
        if tools
        else "All models have 768 tokens per turn. Unaided covers 96 pairs, alongside 16 supplied evidence pairs and 24 games.",
        "",
        "Kept and Missed count teacher successes. Extra counts other successes. Gained and Lost compare teacher successes with the same starting model without the edit. Reopen must reproduce all original actions.",
        "",
        "| Layout | Change | Task | Solved | Teacher | Kept | Missed | Extra | Gained | Lost |",
        "|---|---|---|" + "---:|" * 7,
        *rows,
        "",
        "Buffer size and total generation time are measured on the same panel.",
        "",
        "| Layout | Change | MiB | Seconds |",
        "|---|---|---:|---:|",
        *costs,
        "",
        *(
            [
                "### Which searches did the rank two change recover?",
                "",
                "New counts complete pairs the starting file missed. The next five columns classify the original actions on these pairs. After valid calls and citations the model either repeated a verdict or reversed the two answers. One or Neither means only one or neither question had the required calls and citations. The last column counts new pairs also solved by swapping scales at layer 25 on the same layout.",
                "",
                "| Layout | Change | Task | New | Both no | Both yes | Reversed | One | Neither | Also layer 25 |",
                "|---|---|---|" + "---:|" * 7,
                *traces,
                "",
                "### Which side of the threshold did each model solve?",
                "",
                "In each half of this test the evidence and required calls stay fixed across two opposite questions. The 96 search pairs split evenly by whether the measurement meets the threshold. Each row counts successes on both questions. Records counts distinct exhibit names among those successes. Multiple evidence settings use the same exhibit.",
                "",
                "| Layout | Edit | At least /48 | Below /48 | Records |",
                "|---|---|---:|---:|---:|",
                *sides,
                "",
            ]
            if traces
            else []
        ),
    ]


def report(teachers):
    return [*probes(), *deployment(v.TOOLS, teachers), *deployment(v.THINK, teachers)]
