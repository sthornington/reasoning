"""Publish only aggregate effects of conserving the common component in attention."""

from statistics import mean

import dense_head_first_score as d
from followups import row

f, w, t, s = d.f, d.w, d.t, d.s
TITLE = "### Does preserving the shared value improve the compact model?"
PREDICTIONS = ("donor", "attenuated", "first_value", t.VIEWS[0], *d.DRAWS)


def table(data):
    rows = []
    for k in w.SOURCE:
        original = data[k + "-" + w.SUM]["before"]
        for label in w.MODES:
            values = original if label == "original" else data[k + "-" + label]["after"]
            count = sum(x < y for x, y in zip(values, original, strict=True))
            rows.append(
                row(
                    k,
                    label,
                    f"{mean(values):.6f}",
                    count if label != "original" else "–",
                )
            )
    return rows


def measurements(data, runs):
    decisions, raw, split, overhead, timing = [], [], [], [], []
    for k in w.SOURCE:
        flags = d.predictions(data, k)
        decisions.append(
            row(k, *("yes" if flags[name] else "no" for name in PREDICTIONS))
        )
    for arm in w.ALL:
        rec = data[arm]
        if arm in w.SCANS:
            vals = rec[d.SPLIT]
            overhead.append(
                row(
                    arm,
                    f"{rec['error']:.6f}",
                    *(f"{v:.5f}" for v in d.means(vals)),
                    sum(v[2] for v in vals.values()),
                )
            )
            if arm != s.WIDE:
                for mode in (s.SELF, s.DONOR):
                    block = rec[mode]
                    for stage in ("average", *d.STAGES):
                        dist, err, flips = (
                            (*d.means(block), sum(v[2] for v in block.values()))
                            if stage == "average"
                            else block[stage]
                        )
                        split.append(
                            row(arm, mode, stage, f"{dist:.5f}", f"{err:.5f}", flips)
                        )
        if arm != s.WIDE:
            entries = rec[d.ORDINARY]
            for key in ("average", *d.STAGES, *d.DRAWS):
                dist, err, flips = (
                    (*d.means(entries), sum(entries[z][2] for z in d.STAGES))
                    if key == "average"
                    else entries[key]
                )
                raw.append(row(arm, key, f"{dist:.5f}", f"{err:.5f}", flips))
        for mode, doc in runs[arm]["runs"].items():
            timing.append(
                row(
                    arm,
                    mode,
                    f"{sum(doc['buffers'].values()):,.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
    return [
        "Donor asks whether changing the first token alone in the starting compact model improves both mean distribution distance and mean change error. Smaller effect asks whether both absolute effects of the transplant shrink after the correction. Value asks whether the first-token value discrepancy falls. The final four columns ask whether the ordinary corrected file beats its own original and contrast control on both measures. Histories averages four stages equally. Both answer draws must pass. Negation is separate.",
        "",
        "| Selection | Donor | Smaller effect | Value | Histories | First draw | Second draw | Negation |",
        "|---|---|---|---|---|---|---|---|",
        *decisions,
        "",
        "Value error pools squared discrepancy on the first token from layers 1 through 25 and divides by the wider model's squared value energy. The layer-zero states matched exactly. The three split columns compare each model with itself when reading the first token separately versus the unsplit prompt. Flips count different top tokens.",
        "",
        "| File | Value error | Split distance | Split change error | Split flips /256 |",
        "|---|---:|---:|---:|---:|",
        *overhead,
        "",
        "For the causal test the first token is read by itself in every file. Self uses its own state. Donor substitutes the 3.25B student's state. Each recipient computes all later tokens itself. Both compare with the wider student's split run. Restoring each original state reproduced all logits exactly.",
        "",
        "| File | First token | Stage | Distance | Change error | Flips |",
        "|---|---|---|---:|---:|---:|",
        *split,
        "",
        "In ordinary deployment all tokens come from the same model and each prompt is read in one pass. Distance measures mean squared Hellinger distance. Change error measures the relative squared discrepancy in how paired changes of input shift the square roots of probabilities. Average rows use four stages of 64 histories and sum flips over 256 decisions. First and second cover 112 immediate-answer decisions each. Negation covers 32 more. These reused panels compare to the wider student and cannot measure retention of teacher reasoning.",
        "",
        "| File | Panel | Distance | Change error | Flips |",
        "|---|---|---:|---:|---:|",
        *raw,
        "",
        "Each entry includes startup and 256 prompt evaluations. Buffers sum reported native allocations. Histories and answers use ordinary deployment. Reset repeats self. Earlier ordinary timings are in the original query reduction comparison.",
        "",
        "| File | Mode | Buffers MiB | Seconds |",
        "|---|---|---:|---:|",
        *timing,
        "",
    ]


def report():
    if not w.DONE.exists():
        return []
    data = w.checked()
    lines = [
        TITLE,
        "",
        "When every position supplies the same value vector, the attention weights sum to one for every query. This is always true at the first token. In a group of four heads, the response to a common value depends on the sum of the four output matrices. We retain the same two queries per group as the original merge or its random replication. Sum makes the two replacement coefficients for each missing head add to one. Contrast changes the coefficients by an equal distance while leaving the original sum alone.",
        "",
        "The output matrix error compares the original sum with the sum of the two stored matrices after four-bit packing. It is squared error relative to the original squared norm, averaged over 208 groups. Every compact deployment still uses 2,918,562,816 parameters and 1,339,421,952 bytes with the original adapter. All bytes outside the attention output matrices were verified unchanged against the corresponding compact file.",
        "",
        "| Selection | Correction | Matrix error | Improved groups /208 |",
        "|---|---|---:|---:|",
        *table(data),
        "",
    ]
    if not d.SCORE.exists():
        return lines + [
            "First-token intervention and end-to-end results are pending.",
            "",
        ]
    return [*lines, *measurements(d.checked(), f.checked())]
