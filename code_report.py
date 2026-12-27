"""Aggregate the verified discrete projection studies."""

from statistics import mean

import code_deploy as d
import code_fit as c
import live_reserve as live
import trained_report as tr
from followups import row
from logic_report import live_scores
from prefix_report import direct
from reasoning_guard_report import TITLES
from width_study import read


def mapping():
    if not c.DONE.is_file():
        return []
    record = read(c.DONE)
    controls = []
    scores = []
    names = {"sorted": "Sorted file", **c.ARMS}
    for arm, title in names.items():
        if arm in c.ARMS:
            meta = c.checked(arm)
            layers = record["layers"][arm]
            changes = sum(t["metrics"][2] for t in layers)
            denom = c.RANGE * c.F.N * c.F.HIDDEN
            ratios = [x["metrics"][1] / x["metrics"][0] for x in layers]
            controls.append(
                row(
                    title,
                    f"{changes:,}",
                    f"{changes / denom:.3%}",
                    f"{1 - mean(ratios):.2%}",
                    f"{meta['bytes']:,}",
                )
            )
        for group in c.GROUPS:
            level, contrast, top = record["scores"][arm][group]
            before = record["scores"]["sorted"][group]
            if len(level) != len(contrast) or len(level) != (
                64 if group == "work" else 48
            ):
                raise ValueError("Incomplete internal comparison")
            scores.append(
                row(
                    title,
                    group.capitalize(),
                    f"{mean(level):.5f}",
                    f"{mean(contrast):.5f}",
                    sum(a < b for a, b in zip(contrast, before[1], strict=True))
                    if arm != "sorted"
                    else "–",
                    len(level),
                    f"{top}/{2 * len(level)}",
                )
            )
    return [
        "## Can three-bit weights preserve a changed decision?",
        "",
        "Take the trained Q4 file as the reference. [Adjust signed levels](ACTIVATIONS.md#can-we-change-individual-three-bit-values-to-preserve-a-decision) in the sorted Q3_K projections. The number of parameters, all scales and all unrelated weights stay fixed. All three fits use the same inputs. Output fit minimizes the projection error on each input. Changed input adds the error on the difference between matched inputs. Unrelated pairs uses deliberately mismatched differences.",
        "",
        "Count individual codes that differ after six rounds, excluding padding. Reduction is the mean fractional drop in each layer’s own calibration objective. Different objectives do not have a common scale.",
        "",
        "| Edit | Levels changed | Share | Reduction | File bytes |",
        "|---|---:|---:|---:|---:|",
        *controls,
        "",
        "On independent examples, compare the next-token distribution to the trained Q4 reconstruction. TV is the mean total variation. Change error measures how far the difference between two predictions moves away from its reference. Lower is better for both. Improved counts pairs with less change error than the sorted version. Agree counts individual top-token matches. Work uses both questions with each generated prefix at up to 16 and 48 tokens, so these observations share questions.",
        "",
        "The BF16 reconstruction uses the original channel order. Each intervention on all 26 projection outputs reproduced the physical weight edit and passed rollback checks. The following deployment tests use the packed files in their actual sorted order.",
        "",
        "| Edit | Input | TV | Change error | Improved | Pairs | Agree |",
        "|---|---|---:|---:|---:|---:|---:|",
        *scores,
        "",
    ]


def conservation(parent, before, now):
    return [
        len(now),
        len(parent & now),
        len((parent - before) & now),
        len((before & parent) - now),
        len(before - now),
        len(now - before),
    ]


def maps():
    m = d.m
    rows = []
    intervals = []
    source = c.trained.PARENT
    if not any(m.marker(k).is_file() for k in c.KEYS):
        return []
    sets = {}
    for k, title in [
        (source, "Trained Q4"),
        (d.SORTED, "Sorted file"),
        *((k, c.ARMS[a]) for k, a in c.KEYS.items()),
    ]:
        if not m.marker(k).is_file():
            continue
        right, five, six = m.score(m.checked(k))
        now = five & six
        sets[k] = now
        if k == source:
            continue
        rows.append(row(title, right, *conservation(sets[source], sets[d.SORTED], now)))
        if k != d.SORTED:
            intervals.append(row(title, *tr.paired_sets(sets[d.SORTED], now, m.N)))
    return [
        "### How many lost decisions did the new values recover?",
        "",
        "On the repeated matched corrections, the trained Q4 model solved 75 sets of six. The sorted file kept 63 and missed 12. Shared counts Q4 successes still present, Recovered counts previously missing Q4 sets, and Dropped counts previously shared sets now lost. Lost and New compare against every sorted-file success.",
        "",
        "| Edit | Exact /576 | Sets /96 | Shared | Recovered | Dropped | Lost | New |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Resample 32 whole maps for exploratory intervals on the change in complete sets. Up and Down count maps with more or fewer complete starts than the sorted file.",
        "",
        "| Edit | Kept | Lost | New | Up | Down | Net pp | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *intervals,
        "",
    ]


def report():
    out = mapping()
    if out:
        out.extend(maps())
        out.extend(deployed())
    return out


def deployed():
    rows = []
    runtime = []
    reasoning = []
    prior = None
    source = c.trained.PARENT
    for k, arm in c.KEYS.items():
        if not d.trace.tool.done(k).is_file():
            continue
        if prior is None:
            parent = direct(
                c.trained.d.config(*c.trained.d.ROLES[source]), source, c.trained.SOURCE
            )
            prior = direct(
                d.baseline.config(d.SORTED), d.SORTED, c.trained.SOURCE, d.SORTED
            )
        current = direct(d.config(k), k, c.trained.SOURCE, k)
        for skill, items in current.items():
            rows.append(
                row(
                    c.ARMS[arm],
                    skill,
                    len(parent[skill]),
                    len(prior[skill]),
                    *conservation(parent[skill], prior[skill], items),
                )
            )
        for name, title in ([(d.SORTED, "Sorted file")] if not runtime else []) + [
            (k, c.ARMS[arm])
        ]:
            log = read(d.trace.tool.done(name))
            runtime.append(
                row(
                    title,
                    f"{sum(log['buffers'].values()):,.1f}",
                    f"{log['seconds']:.2f}" if log["seconds"] is not None else "–",
                )
            )
        if live.path(k, "reserve").is_file():
            leader, _ = live_scores("teacher", "ordinary")
            trained, _ = live_scores(source, "reserve")
            baseline, _ = live_scores(d.SORTED, "reserve")
            actual, _ = live_scores(k, "reserve")
            for task, items in actual.items():
                reasoning.append(
                    row(
                        c.ARMS[arm],
                        TITLES[task],
                        len(trained[task]),
                        len(baseline[task]),
                        *conservation(trained[task], baseline[task], items),
                        len(leader[task] - items),
                    )
                )
    if not rows:
        return []
    out = [
        "### Do any gains survive across tasks?",
        "",
        "The first comparison allows 24 tokens per reply. Read supplies both records. Search requires the student to use the tools. Shared, Recovered and Dropped track successes from the trained Q4 parent. Lost and New cover all successes before and after the code changes.",
        "",
        "| Edit | Task | Parent | Sorted | Edited | Shared | Recovered | Dropped | Lost | New |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "GPU MiB totals reported model, cache and compute buffers. Seconds sums the 288 route calls with no timing for partial runs. These are single observations under varying background load.",
        "",
        "| Edit | GPU MiB | Seconds |",
        "|---|---:|---:|",
        *runtime,
        "",
    ]
    if reasoning:
        out.extend(
            [
                "At 768 tokens per reply, score paired successes and games. Missed counts teacher successes absent from the edited file.",
                "",
                "| Edit | Task | Parent | Sorted | Edited | Shared | Recovered | Dropped | Lost | New | Missed |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *reasoning,
                "",
            ]
        )
    return out
