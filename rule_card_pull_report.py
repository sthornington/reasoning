"""Report the distinction between paired activation rescue and standalone weight edits."""

from statistics import fmean

import rule_card_pull as p
from followups import row


def counts(base, rows):
    before, now = p.e.hits(base), p.e.hits(rows)
    target = set(range(3, 48, 4))
    return (
        *(sum(i % 4 == j for i in now) for j in range(4)),
        len((now - before) & target),
        len((before - now) - target),
        len(p.e.complete(rows)),
    )


def gaps(before, changed, clean):
    """Always select on the unedited decision without the measurement."""
    values = []
    for key in p.e.PANELS:
        base, current = before[key], changed[key]
        p.c.check_rows(base)
        p.c.check_rows(current)
        for j in range(3, 48, 4):
            if not clean or base[j - 2][2]:
                values.append((base[j][1], current[j][1]))
    if not values:
        return [0, "—", "—", 0, 0, 0]
    return [
        len(values),
        *(f"{fmean(col):.4f}" for col in zip(*values, strict=True)),
        sum(y > x for x, y in values),
        sum(y < x for x, y in values),
        sum(y == x for x, y in values),
    ]


def report():
    if not p.DONE.is_file():
        return []
    data = p.records()
    before = data["before"]
    one = data["files"][p.ARMS[0]]
    fit = []
    rows = []
    scores = []
    for key in p.e.PANELS:
        rows.append(row("Original", "Original", key, *counts(before[key], before[key])))
    for arm, rec in data["files"].items():
        fit.append(
            row(
                arm,
                *(
                    f"{fmean(part):.6f}"
                    for part in zip(*rec["fit"].values(), strict=True)
                ),
            )
        )
        for kind in ("activation", "weight"):
            for label, clean in (("All", False), ("Clean correct", True)):
                scores.append(row(arm, kind, label, *gaps(before, rec[kind], clean)))
            for key in p.e.PANELS:
                rows.append(row(arm, kind, key, *counts(before[key], rec[kind][key])))
    return [
        "### Could the same adapter reuse the response without a distractor?",
        "",
        f"The [adapter intervention](ACTIVATIONS.md#can-the-student-reuse-its-own-adapter-response-when-a-measurement-is-irrelevant) kept all {one['parameters']:,} parameters in {one['bytes']:,} bytes including the adapter. Reload and rollback checks passed. Activation uses the matching prompts during testing. Weight uses only the edited model.",
        "",
        "Each display has twelve cases. Missing needs the database and Card needs the archive. The next two columns repeat those displays with an unrelated measurement. Gained counts recovered archive openings on Card with a distractor. Lost elsewhere counts newly incorrect actions across the other three displays. All requires the correct first token in all four. Finished commands and supported decisions are separate tests.",
        "",
        "| File | Intervention | Wording | Missing | Card | Missing with distractor | Card with distractor | Gained | Lost elsewhere | All /12 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "These exploratory margins subtract the strongest competing logit from the score of the correct archive token with the distractor. Higher is better. Clean correct selects the subset where the original model chose the right token without the distractor. All four wordings of the same decisions contribute, so rows within a topic are related.",
        "",
        "| File | Intervention | Subset | Cases | Original | Changed | Improved | Worsened | Tied |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *scores,
        "",
        "These means over sixteen layers use the rounded input factors on the selection sample. Change is the requested coefficient displacement norm. Error and leakage are squared errors relative to its square on the 48 openings and 392 protected positions, respectively.",
        "",
        "| File | Change | Error | Leakage |",
        "|---|---:|---:|---:|",
        *fit,
        "",
    ]
