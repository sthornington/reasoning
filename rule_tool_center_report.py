"""Separate a tagged intervention from a weight edit on the same openings."""

from statistics import fmean

import rule_handoff_report as handoff
import rule_tool_center as c
from followups import row


def result(before, tagged, edited, target):
    """Measure the actual full-vocabulary choices and error in the fitted shift."""
    for values in (before, tagged, edited):
        c.check_rows(values)
    kept = handoff.hits(edited) & handoff.hits(before)
    error = fmean(
        abs(post[0] - pre[0] - shift)
        for pre, post, shift in zip(before, edited, target, strict=True)
    )
    return [
        *handoff.breakdown(tagged),
        *handoff.breakdown(edited),
        len(kept),
        f"{c.gap.means(edited)[2]:+.3f}",
        f"{error:.3f}",
    ]


def report():
    if not c.DONE.is_file():
        return []
    data = c.records()
    fits = []
    choices = []
    for key in c.BASES:
        v = data["trials"][key]
        fits.append(
            row(
                key,
                *(f"{x:+.3f}" for x in v["centers"]),
                *(f"{v['norms'][k]:.4f}" for k in c.ARMS),
            )
        )
        shifts = dict(
            zip(c.ARMS, zip(*c.desired(v["centers"]), strict=True), strict=True)
        )
        for sample in c.h.PANELS:
            ideal = v["ideal"][sample]
            before = ideal["before"]
            for k in ("before", *c.ARMS):
                actual = before if k == "before" else v["edited"][k][sample]
                values = result(before, ideal[k], actual, shifts.get(k, [0] * 48))
                if k == "before":
                    values[:3] = ["–"] * 3
                    values[-1] = "–"
                choices.append(row(key, sample, k.removeprefix("center-"), *values))
    size = data["files"][c.ARMS[0]]
    old = c.old.records()["files"][c.PARENT]
    return [
        "### Can a single rank correct the opening tool choice?",
        "",
        "The [projection experiment](ACTIVATIONS.md#can-the-final-projection-remove-the-measurement-shift-without-a-tag) uses 48 Select openings and 392 protected positions in each model. Empty and Other give the mean database minus web score with no measurement and with an unrelated measurement. Matched subtracts the appropriate mean, Common subtracts their average and Reversed exchanges them. The last three columns give the Frobenius norm of the added weight matrix.",
        "",
        "| Model | Empty | Other | Matched | Common | Reversed |",
        "|---|---:|---:|---:|---:|---:|",
        *fits,
        "",
        "Tagged applies the shift directly at the final residual using the known measurement condition. The edit must infer the correction from the model’s own activations. Both compete against the full vocabulary. Empty and Other require both card states correct. Four requires all four openings for one decision. Each count is out of 12. Kept counts previously correct pairs retained by the edit out of the 24 possible pairs. Shift is the remaining mean effect of the unrelated measurement. Error is the mean absolute difference between requested and achieved shifts in logits. Reworded uses the same decisions as Check.",
        "",
        "| Model | Sample | Edit | Tagged empty | Tagged other | Tagged four | Edit empty | Edit other | Edit four | Kept | Shift | Error |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *choices,
        "",
        f"Only {c.PARENT} was exported. Each variant adds {size['parameters'] - old['parameters']:,} parameters and {size['bytes'] - old['bytes']:,} bytes for a total of {size['parameters']:,} parameters in {size['bytes']:,} bytes. Reloading each adapter and its base reproduced every measured opening score and choice. Removing the edit restored the original measurements in all three models. A correct opening alone cannot establish successful research or reasoning.",
        "",
    ]
