"""Aggregate correspondence, matched decisions, byte and time measurements."""

import dense_value_score as d
from followups import row

p, v, s = d.p, d.v, d.s
TITLE = "### Does an edit learned on other instructions transfer to reasoning?"


def report():
    if not v.READY.exists() or not p.INPUTS.exists():
        return []
    fit = v.checked()
    p.panel()
    rows = []
    for k in v.CUTS:
        base, prior = s.files(k)[0]
        extra = v.dest(k, v.EDIT).stat().st_size - prior.stat().st_size
        num = s.b.t.a.p.PARAMS + s.b.t.t.fit.count(k)
        rows.append(
            row(
                k,
                f"{fit[k]['train_error']:.4f}",
                f"{v.PARAMS:,}",
                f"{extra:,}",
                f"{num + v.PARAMS:,}",
                f"{base.stat().st_size + prior.stat().st_size + extra:,}",
            )
        )
    out = [
        TITLE,
        "",
        "Block 15 had the largest relative discrepancy in attention values in both narrower models. For each, fit a rank-eight map from its own values to the difference from the wider student on the tool and game instructions. Exclude the first two shared tokens. Compose the map with the value projection and retain the original feed-forward adapter. Forward adds this correction to every token. Reverse subtracts it at identical cost. Training error is the fraction of squared discrepancy remaining before conversion to the deployment format.",
        "",
        "| File | Training error | Extra parameters | Extra bytes | Parameters | Bytes |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "We locked two new draws of 56 pairs each and 16 further negation pairs. The inputs exclude the six-file comparison and the partial-deduction study. Close the work field immediately and compare the distribution for the first answer token with the wider 3.25B Dual student. A change in this measure alone cannot establish a gain in completed reasoning or retention of 120B behavior.",
        "",
    ]
    if not d.SCORE.exists():
        return out + ["Held-out predictions are pending.", ""]
    scores = d.checked()
    values, decisions, effects, costs = [], [], [], []
    for k in s.LAYOUTS:
        run = p.checked(k)
        for mode in p.modes(k):
            item = run[mode]
            extra = s.state(k, s.SELF).stat().st_size if mode in p.SPLIT else 0
            costs.append(
                row(
                    k,
                    mode,
                    f"{item['bytes']:,}",
                    f"{extra:,}",
                    f"{sum(item['buffers'].values()):,.2f}",
                    f"{item['seconds']:.2f}",
                )
            )
        if k == s.WIDE:
            continue
        entry = scores[k]
        for m in v.WEIGHTS:
            values.append(row(k, m, *(f"{x:.5f}" for x in entry["values"][m])))
        flags = d.decisions(entry)
        decisions.append(
            row(
                k,
                *(
                    "yes" if flags[f] else "no"
                    for f in ("localized", "values", "answers")
                ),
            )
        )
        for m in (*p.SPLIT[:-1], *p.NATIVE[:-1]):
            for name in d.PARTS:
                h, rel, n = entry["effects"][m][name]
                effects.append(row(k, m, name, f"{h:.6f}", f"{rel:.5f}", n))
    return [
        *out,
        "The stored-state test requires changing block 15 alone to beat the original, opposite shift and block 16. The weight test requires forward to beat raw and reverse. Value error is evaluated on the new instruction message. The two output tests each require less error on both measures in both draws. Negation is reported separately.",
        "",
        "| File | Block 15 localized | Value error reduced | Weight edit passed both draws |",
        "|---|---|---|---|",
        *decisions,
        "",
        "Value error divides the realized squared discrepancy by the unedited discrepancy. A value below one is better. Shift error divides the squared difference between realized and intended updates by the squared length of the intended update. Cosine measures their alignment. All earlier layers and block 15 keys matched exactly after loading each weight edit.",
        "",
        "| File | Weight edit | Value error | Shift error | Cosine |",
        "|---|---|---:|---:|---:|",
        *values,
        "",
        "The split-prompt tests exchange only the stored system values. Self uses the recipient, single uses block 15 from the wider file, neighbor uses block 16, opposite reverses the block 15 shift, and values uses all layers. Raw, forward and reverse process the whole prompt without saved states. Each test uses a wider reference with the same prompt processing. Distance is mean squared Hellinger distance. Change error is relative squared disagreement about the difference between paired prompts in square roots of probabilities. Flips count changes of the winning token relative to the wider reference. Each draw has 112 decisions and negation has 32.",
        "",
        "| File | Mode | Group | Distance | Change error | Flips |",
        "|---|---|---|---:|---:|---:|",
        *effects,
        "",
        "Reset restores self and restore reopens raw weights. Each reproduced the original logits exactly. Timing covers model startup and the 256 prompt measurements. Buffers sum the reported native allocations. Stored states are additional files on disk.",
        "",
        "| File | Mode | Model and adapter bytes | State bytes | Buffers MiB | Seconds |",
        "|---|---|---:|---:|---:|---:|",
        *costs,
        "",
    ]
