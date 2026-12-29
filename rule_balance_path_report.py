"""Aggregate paired numerical interventions without exposing any prompts."""

import random
from statistics import fmean

import rule_balance_path as r
from followups import row


def difference(values, wide, stage):
    left = r.contrast(values)
    right = r.contrast(wide)
    start = r.STAGES.index(stage) * r.N
    return fmean(abs(left[i] - right[i]) for i in range(start, start + r.N))


def contrast_scores(base, result, wide, stage):
    prior = r.paired(base, stage)
    now = r.paired(result, stage)
    full = r.paired(wide, stage)
    return [
        len(now),
        len(now - prior),
        len(prior - now),
        len(now & full),
        len(full - now),
        f"{difference(result, wide, stage):.4f}",
    ]


def interval(deltas):
    """Keep all calculation stages and all four sites of a history together."""
    if len(deltas) != r.N:
        raise ValueError("Incomplete history panel")
    rng = random.Random(r.SEED + 2)
    means = sorted(fmean(rng.choices(deltas, k=r.N)) for _ in range(1000))
    return fmean(deltas), means[24], means[974]


def error_deltas(wide, comparisons):
    reference = r.contrast(wide)
    per_history = [[] for _ in range(r.N)]
    for current, control in comparisons:
        for j, (a, b, v) in enumerate(
            zip(r.contrast(current), r.contrast(control), reference, strict=True)
        ):
            per_history[j % r.N].append(abs(a - v) - abs(b - v))
    return [fmean(values) for values in per_history]


def paired_table(data):
    check = data["check"]
    matched = data["files"][r.ARMS[0]]["tests"]["check"]
    controls = {
        r.PARENT: check["base"],
        **{k: data["files"][k]["tests"]["check"] for k in r.ARMS[1:]},
    }
    contrasts = [
        (
            "Single layer",
            "Partner",
            [(v["matched"], v["partner"]) for v in check["interventions"].values()],
        ),
        *(("Four layers", k, [(matched, control)]) for k, control in controls.items()),
    ]
    return [
        row(
            scope,
            name,
            *(f"{x:+.4f}" for x in interval(error_deltas(check["wide"], pairs))),
        )
        for scope, name, pairs in contrasts
    ]


def report():
    if not r.DONE.is_file():
        return []
    data = r.records()
    first = data["files"][r.ARMS[0]]
    moves = []
    totals = []
    surveys = []
    for key, values in data["moves"].items():
        for i, add, remove in values:
            moves.append(row(key, i, add, remove))
    for split in r.SPLITS:
        survey = data[split]
        base = survey["base"]
        wide = survey["wide"]
        for stage in r.STAGES:
            for name, scores in [
                (r.mix.WIDE, wide),
                (r.PARENT, base),
                *((k, x["tests"][split]) for k, x in data["files"].items()),
            ]:
                totals.append(
                    row(split, stage, name, *contrast_scores(base, scores, wide, stage))
                )
            for i, obs in survey["interventions"].items():
                for key, x in obs.items():
                    surveys.append(
                        row(
                            split, stage, i, key, *contrast_scores(base, x, wide, stage)
                        )
                    )
    return [
        "### Which channel exchanges preserved the calculation?",
        "",
        f"The [paired arithmetic intervention](ACTIVATIONS.md#can-the-response-to-an-operand-guide-a-weight-exchange) exchanges one retained group with one omitted group in four layers. Each deployment has {first['parameters']:,} parameters and {first['bytes']:,} bytes with the adapter. The exports passed reload and rollback.",
        "",
        "These probes supply the expression and any correct leading digits shared by a pair. Each pair requires the first differing digit correct in both questions against the whole vocabulary. Prior is Half High. Kept and missed refer to the wider student, which supplies the calibration target. Gap error averages the absolute difference from the wider student's paired digit contrast in logits. The 120B teacher comparison uses separate autonomous tasks.",
        "",
        "| Split | Calculation | File | Pairs /24 | Gained | Lost | Kept | Missed | Gap error |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "On Check, negative differences favor the matched change. Each interval uses 1,000 paired bootstrap draws of the 24 histories. Each draw keeps all three calculations together, including all four sites in the single-layer comparison. These are separate exploratory intervals.",
        "",
        "| Check | Control | Gap error difference | Lower 95% | Upper 95% |",
        "|---|---|---:|---:|---:|",
        *paired_table(data),
        "",
        "The lists use original zero-based group indices. All three files keep the same channel counts in each layer.",
        "",
        "| Selection | Layer | Restored | Removed |",
        "|---|---:|---:|---:|",
        *moves,
        "",
        "Each row below changes only one layer in the original file. Matched recomputes the changed response to this prompt. Partner adds the change from the other member of the same pair instead. We verified every matched intervention against the corresponding one-layer weight exchange.",
        "",
        "| Split | Calculation | Layer | Change | Pairs /24 | Gained | Lost | Kept | Missed | Gap error |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *surveys,
        "",
    ]
