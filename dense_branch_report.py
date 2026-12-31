"""Compare partial and simultaneous restorations of the last feed-forward output."""

import dense_branch_audit as audit
import dense_cutoff_clamp_report as clamp
from followups import row

parts = audit.parts
old, direct, m = parts.earlier, clamp.direct, clamp.m
START = "**Does the base model or its adapter account for the reversal?**"
MODES = ("normal", "base", "adapter", "both")


def effect(scores):
    return (scores[4] + scores[5], -scores[6])


def dominant(normal, full, target, other):
    def greater(a, b, t, r):
        return b > a and 4 * (t - a) >= 3 * (b - a) and t > r

    return all(
        greater(*x)
        for x in zip(*(effect(v) for v in (normal, full, target, other)), strict=True)
    )


def verdict(metrics):
    for key, other in (("base", "adapter"), ("adapter", "base")):
        if dominant(metrics["normal"], metrics["both"], metrics[key], metrics[other]):
            return key
    return "unresolved"


def groups(ordinary, partial):
    normal, full = clamp.contrasts(ordinary)
    if normal["unchanged"] != partial["unchanged"]:
        raise ValueError("Mismatched baseline")

    def select(key):
        return {
            "unchanged": partial["unchanged"],
            "zero": partial[key + " zero"],
            "double": partial[key + " double"],
        }

    return {
        "normal": normal,
        "base": select("base"),
        "adapter": select("adapter"),
        "both": full,
    }


def results(panel):
    if not audit.marker(panel).exists():
        return None
    table = audit.checked(panel)
    inputs = direct.source(panel).data.checked()

    def outcomes(sets):
        return {k: m.outcomes(inputs, v) for k, v in sets.items()}

    sets = groups(
        outcomes(old.checked(panel, parts.ARM)), outcomes(parts.checked(panel))
    )
    estimates = direct.checked(panel)[parts.ARM]
    signs = []
    for j in (0, 1):
        ids = m.group(inputs, j, "same")
        pred = estimates[128 * j : 128 * (j + 1)]
        signs.append({mode: direct.compare(pred, v, ids) for mode, v in sets.items()})
    return table, inputs, sets, signs


def report():
    checks, matching, accuracy, passed = [], [], [], []
    for panel in audit.PANELS:
        res = results(panel)
        if res is None:
            continue
        table, inputs, sets, signs = res
        for mode, (error, addition, small, base, total) in table.items():
            checks.append(
                row(
                    panel,
                    mode,
                    f"{100 * error:.4f}%",
                    f"{addition:.3g}",
                    f"{small:.3f}",
                    f"{base:.3f}",
                    f"{total:.3f}",
                )
            )
        for j, metrics in enumerate(signs):
            label = verdict(metrics)
            passed.append(label)
            for mode, v in metrics.items():
                matching.append(row(panel, j + 1, mode, *v[4:], sum(v[4:6]), label))
            for kind in m.KINDS:
                ids = m.group(inputs, j, kind)
                for mode, values in sets.items():
                    baseline = values["unchanged"]
                    accuracy.append(
                        row(
                            panel,
                            j + 1,
                            kind,
                            mode,
                            len(ids),
                            sum(baseline[i][0] for i in ids),
                            *clamp.changes(values["zero"], baseline, ids),
                            *clamp.changes(values["double"], baseline, ids),
                        )
                    )
    if not checks:
        return []
    result = "The second panel is pending."
    if len(passed) == 4:
        result = (
            "Holding the "
            + passed[0]
            + " response fixed passed the attribution rule in all four sets."
            if len(set(passed)) == 1 and passed[0] != "unresolved"
            else "Neither component met the attribution rule in all four sets."
        )
    return [
        START
        + " [Repeat the intervention on Peak layer 25 head 24](ACTIVATIONS.md#is-the-downstream-change-concentrated-in-the-small-adapter). Base holds the base model’s down projection at the original output. Adapter holds only the low-rank contribution fixed. Both holds both fixed. Normal lets both respond. "
        + result,
        "",
        "The CPU recomputes the adapter from its saved weights. Error measures relative Frobenius distance to GPU outputs over 384 histories. Sum is the largest scaled discrepancy in reconstructing the residual. The last three columns are Frobenius norms. Zero and Double refer to changes from the original state. A large norm alone cannot determine which component controls the direction.",
        "",
        "| Panel | State | Error | Sum | Adapter | Base | Combined |",
        "|---|---|" + "---:|" * 5,
        *checks,
        "",
        "Zero and Double count correctly predicted directions out of 128 each. Same counts score changes with the same sign. A component must recover at least three quarters of the full improvement on both Total and Same and beat the other partial restoration on each. The result for each set is repeated across its four conditions.",
        "",
        "| Panel | Set | Held | Zero | Double | Same | Total | Result |",
        "|---|---|---|---:|---:|---:|---:|---|",
        *matching,
        "",
        "Original counts correct digits on unchanged histories. Gains and losses compare each change with that original result. Scores use forced prefixes and access to the student's own unedited response.",
        "",
        "| Panel | Set | Kind | Held | N | Original | Zero | Gains | Losses | Double | Gains | Losses |",
        "|---|---|---|---|" + "---:|" * 8,
        *accuracy,
        "",
    ]
