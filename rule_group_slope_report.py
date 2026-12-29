"""Compare predicted drift to one-layer interventions and independent exports."""

from statistics import fmean

import rule_group_slope as s
from followups import row
from width_study import read


def probes(data, original, key, stage):
    panel = data[stage]
    for i in s.PROBES:
        mask = data["files"]["slope-" + key]["mask"][i]
        pred = []
        if stage == "selection":
            pred = s.prediction(original[i], mask, panel["signals"][i])
        result = panel["probes"][str(i)][key]
        yield s.stats(panel["base"], result, pred)


def report():
    if not s.DONE.is_file():
        return []
    data = s.records()
    source = read(s.SOURCE.DONE)["data"]
    original = source["original"]
    first = data["files"][s.ARMS[0]]
    reference = source["files"][s.SOURCE.ARMS[0]]
    summary, scans, tests = [], [], []
    for stage in s.m.STAGES:
        before = data[stage]["base"]
        prior = s.f.g.paired(before)
        for name, scores in [
            (s.PARENT, before),
            *((k, v["tests"][stage]) for k, v in data["files"].items()),
        ]:
            hits = s.f.g.paired(scores)
            tests.append(
                row(
                    stage,
                    name,
                    *(sum(t == k for t, _ in hits) for k in s.f.g.TASKS),
                    len(hits),
                    len(hits & prior),
                    len(hits - prior),
                    len(prior - hits),
                )
            )
        for method in s.METHODS:
            values = list(probes(data, original, method, stage))

            def line(site, items, stage=stage, method=method):
                gained, lost, shift, *errors = items
                return row(
                    stage,
                    method,
                    site,
                    f"{gained:g}",
                    f"{lost:g}",
                    f"{shift:.4f}",
                    *([f"{e:.4f}" for e in errors] or ["–", "–"]),
                )

            for i, items in zip(s.PROBES, values, strict=True):
                scans.append(line(i, items))
            sums = [
                sum(v) if j < 2 else fmean(v)
                for j, v in enumerate(zip(*values, strict=True))
            ]
            summary.append(line("Six", sums))
    header = [
        "| Split | Choice | Layer | Pair gains | Pair losses | Mean shift | Path error | Point error |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    return [
        "### Can response margins guide a smaller physical export?",
        "",
        f"The [derivative test](ACTIVATIONS.md#can-the-weakest-token-guide-another-physical-cut) removed another {s.h.DEPTH * s.DROP} groups from Half High. Each export has {first['parameters']:,} parameters and occupies {first['bytes']:,} bytes including the adapter, saving {reference['parameters'] - first['parameters']:,} parameters and {reference['bytes'] - first['bytes']:,} bytes. All reload and rollback tests passed.",
        "",
        "Path accounts for the whole prefix. Point uses only the position predicting the weakest token. Random drops the same number of groups per layer. Pairs require both responses to be correct with correct prefixes supplied, including all required tool actions. Kept, gained and lost refer to Half High. These tests do not measure autonomous generation.",
        "",
        "| Split | File | Products /16 | Tools /24 | Logic /4 | Riddles /4 | Arithmetic /4 | Ordering /4 | Total /56 | Kept | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *tests,
        "",
        "We separately changed one layer at a time. The summary totals gains and losses across six interventions, so a pair can contribute six times. Mean shift is the mean absolute change in the weakest token margin. This is also the error of predicting no change. Path and Point errors compare predictions for each method's actual cuts against measured changes, using mean absolute error in logits. We estimated derivatives only on Selection.",
        "",
        *header,
        *summary,
        "",
        *header,
        *scans,
        "",
    ]
