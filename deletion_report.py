"""Audit physical size and whether improved local fits survive independent generation."""

import math
from itertools import combinations

import deletion_cost as d
import month_progress as mp
import preserve_report as pr
import refit_report as refit
from followups import row
from width_study import read


def pooled(records):
    raw, fit, packed, total = [sum(v) for v in zip(*records, strict=True)]
    if total <= 0 or any(not 0 <= v < math.inf for v in (raw, fit, packed, total)):
        raise ValueError("Invalid pooled error")
    return [math.sqrt(v / total) for v in (raw, fit, packed)]


def overlap(first, second):
    if not first or any(
        len(a) != len(b) or not a for a, b in zip(first, second, strict=True)
    ):
        raise ValueError("Mismatched channel sets")
    losses = [len(set(a) - set(b)) for a, b in zip(first, second, strict=True)]
    return [sum(losses), sum(map(len, first)), sum(1 for n in losses if n)]


def packing(data):
    local = data["local"]
    energy = data["energy"]
    wins, delta, low, high = d.t.contrast(
        (data["unpacked"], energy), (data["losses"], energy)
    )
    return [
        sum(b < a for a, b, c, e in local),
        sum(c < a for a, b, c, e in local),
        sum(c > b for a, b, c, e in local),
        wins,
        f"{delta:+.5f}",
        f"{low:+.5f} to {high:+.5f}",
    ]


def report():
    measured, changes, tools, costs, packed = [], [], [], [], []
    files = ["teacher"]
    labels = d.t.FILES
    for n in (24, 14):
        models = {k: d.checked(k) for k in d.candidates(n) if d.marker(k).exists()}
        if not models:
            continue
        first = next(iter(models.values()))
        base, fit, _ = d.x.sources(n)
        refs = read(d.x.marker(n))["results"]["files"]
        for k in (base, fit, *models):
            if k in models:
                item = models[k]
                packed.append(row(labels[k], *packing(item)))
                local = [*pooled(item["local"]), d.x.error(item, item["unpacked"])]
                details = [f"{v:.5f}" for v in local]
            else:
                item = refs[k]
                details = ["–"] * 4
            measured.append(
                row(
                    labels[k],
                    f"{first['parameters']:,}",
                    f"{first['bytes']:,}",
                    *details,
                    f"{d.x.error(first, item['losses']):.5f}",
                )
            )
        for a, b in combinations(models, 2):
            changes.append(
                row(
                    d.t.WIDTHS[n],
                    labels[a].split(", ")[1],
                    labels[b].split(", ")[1],
                    *overlap(models[a]["indices"], models[b]["indices"]),
                )
            )
        arms = [base, fit, *models]
        files.extend(arms)
        part, amount = mp.comparisons(base, arms)
        tools.extend(part)
        costs.extend(amount)
    if not measured:
        return []
    out = [
        "### Can a channel be removed after its neighbors have already been removed?",
        "",
        "Each [individual ranking](ACTIVATIONS.md#can-a-channel-be-removed-after-its-neighbors-have-already-been-removed) starts from the same 3.22B file. Energy ranks activation energy times output weight energy. Deletion cost estimates the loss after optimally adjusting the remaining columns. Repeated deletion cost recalculates the ranking after dropping 160 channels and again after every further 256. Calibration uses 2,176 positions. The two block controls use the original local cut and its full refit.",
        "",
        "The first three errors pool the squared local differences from the intact feed-forward outputs at the last prompt token across all 26 layers, divide by intact output energy and take the square root. They use intact inputs. The last two measure the change in the final hidden state between premises after all layers are narrowed. For controls without a refit, the fit columns use the original surviving weights before re-encoding. Lower is better. All five measurements use 32 pairs from the [decision test](reports/cognition.md#does-a-better-response-to-the-premise-predict-which-answers-survive). Each reloaded individual edit had to reproduce a wide-model activation intervention and pass rollback.",
        "",
        "| File | Parameters | Bytes | Local cut | Local fit | Local packed | Premise fit | Premise packed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *measured,
        "",
        "Fit wins and packed wins count layers with lower local error than the same surviving channels before fitting. Worse counts layers where packing increased local error over the fit. Pair wins and reduction compare the final premise response after packing with the same fitted model before packing. A negative reduction means packing made the error larger. The descriptive interval uses 2,000 paired resamples within skill and difficulty.",
        "",
        "| File | Fit wins /26 | Packed wins /26 | Worse /26 | Pair wins /32 | Reduction | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---|",
        *packed,
        "",
    ]
    if changes:
        out += [
            "Replacements count retained channels in the first file absent from the second, summed across layers.",
            "",
            "| Width | First | Second | Replacements | Kept per file | Layers changed /26 |",
            "|---|---|---|---:|---:|---:|",
            *changes,
            "",
        ]
    out += refit.retention(d.candidates)
    if tools:
        out += [
            "The independent search catalog uses the same evidence and tool budget for each comparison. Done requires the shortest valid search and a correct answer. Reading supplies the evidence directly. Gains and losses compare the teacher matches with the local block cut at this width. All lost also counts losses on teacher misses.",
            "",
            "| Tokens | File | Web | Database | Answer | Invalid | Cutoff | Right | Done | Pairs /60 | Reading /24 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *pr.actions(files),
            "",
            "| Panel | File | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *tools,
            "",
            "| Panel | File | Runtime buffers MiB | Total batch seconds |",
            "|---|---|---:|---:|",
            *costs,
            "",
        ]
    return out
