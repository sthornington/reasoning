"""Report aggregate prediction errors and causal changes at both endpoint widths."""

from statistics import fmean

import rule_margin_trace as t
from followups import row

s = t.s
mix = t.mix


def flat(table):
    return [x for k in mix.SIZES for x in table[k]]


def forecast(original, mask, signals):
    estimates = [
        s.prediction(a, b, d)[0]
        for a, b, d in zip(original, mask, signals, strict=True)
    ]
    return [sum(v) for v in zip(*estimates, strict=True)]


def deviation(a, b):
    return fmean(abs(i - j) for i, j in zip(a, b, strict=True))


def changes(base, after, j):
    return [v[j] - x[0] for x, v in zip(base, after, strict=True)]


def breakdown(base, estimate, end, singles):
    """Decompose the signed margin shift, retaining per-answer additivity."""
    fixed = changes(base, end, 0)
    original_position = changes(base, end, 1)
    actual = changes(base, end, 2)
    total = [sum(v) for v in zip(*(changes(base, a, 0) for a in singles), strict=True)]
    components = []
    for d, solo, x, y, z in zip(
        estimate, total, fixed, original_position, actual, strict=True
    ):
        components.append([d, solo - d, x - solo, y - x, z - y, z])
    return [fmean(c) for c in zip(*components, strict=True)]


def reasons(base, observations):
    counts = [0] * 4
    for (_, ok), (x, y, z, new) in zip(base, observations, strict=True):
        if ok and not new:
            idx = next((j for j, gap in enumerate((x, y, z)) if gap < 0), 3)
            counts[idx] += 1
    return counts


def site_table(base, cut, forward, reverse):
    def correct(items):
        return {i for i, v in enumerate(items) if v[-1]}

    prior = correct(base)
    before = correct(cut)
    lost = prior - before
    after = correct(reverse)
    missing = prior - correct(forward)
    saved = lost & after
    drop = changes(base, forward, 0)
    restore = [a[0] - b[0] for a, b in zip(cut, reverse, strict=True)]
    return [
        len(missing),
        len(saved),
        len(saved & missing),
        len(before - after),
        f"{fmean(drop):+.4f}",
        f"{fmean(restore):+.4f}",
        f"{deviation(drop, restore):.4f}",
    ]


def overlap(base, cut, drops, restores):
    """Count each lost response once and keep its layer counts fixed for chance."""
    lost = recovered = shared = events = matches = 0
    expected = 0.0
    if not drops or len(drops) != len(restores):
        raise ValueError("Unmatched layer interventions")
    before = zip(*drops, strict=True)
    after = zip(*restores, strict=True)
    for prior, now, removed, replaced in zip(base, cut, before, after, strict=True):
        if not prior[-1] or now[-1]:
            continue
        lost += 1
        fails = {i for i, r in enumerate(removed) if not r[-1]}
        saves = {i for i, r in enumerate(replaced) if r[-1]}
        recovered += bool(saves)
        shared += bool(fails & saves)
        events += len(saves)
        matches += len(fails & saves)
        expected += len(fails) * len(saves) / len(drops)
    return [lost, recovered, shared, events, matches, f"{expected:.2f}"]


def successes(rows):
    actions = {
        (key, j) for key in t.m.turns.KINDS for j, (_, ok) in enumerate(rows[key]) if ok
    }
    searches = {
        (key, j)
        for key, values in mix.group(rows).items()
        if key in mix.PATHS and key != "Reading"
        for j, (_, ok) in enumerate(values)
        if ok
    }
    return actions, searches


def coverage(parent):
    rows = []
    for split in t.m.STAGES:
        baseline = parent[split]["base"]
        before = successes(baseline)
        for arm, values in [
            (s.PARENT, baseline),
            *((k, v["tests"][split]) for k, v in parent["files"].items()),
        ]:
            counts = []
            for prior, current in zip(before, successes(values), strict=True):
                counts.extend(
                    (
                        len(current),
                        len(prior & current),
                        len(current - prior),
                        len(prior - current),
                    )
                )
            rows.append(row(split, arm, *counts))
    return [
        "The paired tool test can reach zero while individual actions still work. Actions include intermediate requests, verdicts and supplied readings. Each search requires every action through the verdict for one evidence condition, excluding reading controls. Correct preceding tokens and tool histories are supplied. Kept, gained and lost compare the same cases with Half High. Independent deployment uses real generated histories.",
        "",
        "| Split | Layout | Actions /156 | Kept | Gained | Lost | Searches /60 | Kept | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def summary(parent, original, trace):
    proposals = []
    decomposition = []
    missed = []
    effects = []
    unique = []
    stages = s.m.STAGES if trace else ("selection",)
    for split in stages:
        base = flat(parent[split]["base"])
        survey = trace[split] if trace else None
        for arm in s.ARMS:
            v = parent["files"][arm]
            estimate = forecast(
                original, v["mask"], (survey or parent[split])["signals"]
            )
            observed = changes(base, flat(v["tests"][split]), 0)
            fixed_error = "–"
            if survey:
                endpoint = flat(survey["deployed"][arm])
                fixed_error = f"{deviation(estimate, changes(base, endpoint, 0)):.4f}"
                misses = reasons(base, endpoint)
                missed.append(row(split, arm, sum(misses), *misses))
                if arm == t.PATH:
                    layers = [str(i) for i in range(t.h.DEPTH)]
                    singles = [flat(survey["drop"][k]) for k in layers]
                    parts = breakdown(base, estimate, endpoint, singles)
                    decomposition.append(row(split, *(f"{x:+.4f}" for x in parts)))
                    restores = [flat(survey["restore"][k]) for k in layers]
                    unique.append(
                        row(split, *overlap(base, endpoint, singles, restores))
                    )
                    for k, alone, restore in zip(
                        layers, singles, restores, strict=True
                    ):
                        effects.append(
                            row(split, k, *site_table(base, endpoint, alone, restore))
                        )
            proposals.append(
                row(
                    split,
                    arm,
                    f"{fmean(estimate):+.4f}",
                    f"{fmean(observed):+.4f}",
                    f"{fmean(map(abs, observed)):.4f}",
                    f"{deviation(estimate, observed):.4f}",
                    fixed_error,
                )
            )
    lines = [
        "### Do local predictions add up after removing weights across the model?",
        "",
        "For each exported layout we sum the whole-prefix derivatives of all 78 removed groups at the starting weights. We then measure the change in the weakest correct-token margin with correct preceding tokens supplied. The [decomposition](ACTIVATIONS.md#why-did-the-sum-of-layer-predictions-miss-the-damage) uses logits and gives equal weight to each of the 220 responses. Several come from the same question. These are diagnostic responses, separate from autonomous completions.",
        "",
        "Predicted and observed are signed mean changes. The last three columns show mean absolute errors. Zero predicts no change. Full compares the estimate to the new weakest margin. Fixed compares it to the gap at the original position against the original rival. All layouts used the Selection responses for calibration or comparison. Check gradients are for diagnosis after fixing all masks.",
        "",
        "| Split | Layout | Predicted | Observed | Zero error | Full error | Fixed error |",
        "|---|---|---:|---:|---:|---:|---:|",
        *proposals,
        "",
        *coverage(parent),
    ]
    if not trace:
        return lines + [
            "The fixed comparisons, Check derivatives and individual restoration tests are pending.",
            "",
        ]
    return lines + [
        "For Path the five signed components add up to the observed change before rounding. Local error compares the sum of 26 isolated physical effects with the derivative forecast. Interaction is the remaining change when all layers change together. Both use the original position and rival. Rival lets the competitor change at that position. Position allows the weakest token to move anywhere in the response.",
        "",
        "| Split | Forecast | Local error | Interaction | Rival | Position | Observed |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *decomposition,
        "",
        "Lost counts previously correct responses. Attribute each loss to the first comparison with a strictly negative margin. Tie counts the remaining losses decided by argmax on zero margin.",
        "",
        "| Split | Layout | Lost | Original rival | New rival | Other position | Tie |",
        "|---|---|---:|---:|---:|---:|---:|",
        *missed,
        "",
        "For Path the first three columns count distinct responses lost, recovered by at least one restoration and recovered in a layer whose isolated removal also caused a loss. The next two count all such recoveries and matches across layers, allowing the same response to recur. The exploratory comparison in the final column gives the expected matches if layer labels were shuffled within each response, keeping its counts of removals that hurt and restorations that helped. This descriptive reference ignores differences between layers.",
        "",
        "| Split | Lost | Recovered | Shared | Recoveries | Matches | Expected matches |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *unique,
        "",
        "Drop removes a layer's three groups from Half High. Restore reinstates the same groups in Path. Recovered counts original successes lost by Path and recovered by this restoration. Shared counts recoveries also lost by Drop. Broken counts Path successes lost on restoration. The last three columns compare the effect of deletion in the original and reduced surroundings at the fixed position against the fixed rival. Difference is the mean absolute discrepancy across responses.",
        "",
        "| Split | Layer | Lost on drop | Recovered | Shared | Broken | Original | Reduced | Difference |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *effects,
        "",
    ]


def report():
    if not s.DONE.exists():
        return []
    return summary(
        s.records(),
        s.read(s.SOURCE.DONE)["data"]["original"],
        t.records() if t.DONE.exists() else None,
    )
