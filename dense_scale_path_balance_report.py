"""Report both aggregate squared error and the effects on typical problem groups."""

import dense_scale_path_balance_trial as trial
import dense_scale_path_report as prior
from dense_channel_report import table
from followups import row

a, d = trial.balance, trial.d
START = "**Do separate readers restore the effect of changing one premise?**"


def report():
    if not a.AUDIT.is_file():
        return []
    info = a.checked(verify=True)
    result = d.checked()
    files, scores, groups = [], [], []
    for m in a.ARMS:
        ref = result["refs"][m]
        effects = result["effects"][m]
        files.append(row(m, ref["parameters"], ref["bytes"], f"{effects['leak']:.9f}"))
        for split in d.SPLITS:
            for k, (n, v, p) in zip(a.tr.LENGTHS, effects[split], strict=True):
                scores.append(row(split, m, k, n, f"{v:.6f}", f"{p:.6f}"))
    for _, m in a.sources():
        for k, (err, up, median, share, trimmed) in zip(
            a.tr.LENGTHS, info[m], strict=True
        ):
            groups.append(
                row(
                    m,
                    k,
                    f"{err:.6f}",
                    up,
                    f"{median:.6f}",
                    f"{share:.6f}",
                    f"{trimmed:.6f}",
                )
            )
    return [
        START
        + " [Design](ACTIVATIONS.md#can-separating-common-and-premise-dependent-changes-help-at-fixed-rank). Average retains only the opening and eighteen shared directions. Paired adds nine directions for differences between premises. Negative reverses that correction. Leak measures extra signal on the protected training inputs relative to the average squared difference between widths.",
        "",
        *table("File/Parameters/Bytes/Leak", files, 1),
        "Fraction of squared error remaining on fixed inputs. Contrast compares differences within each pair. One is the unchanged compact baseline.",
        "",
        *table("Split/File/Step/Count/Error/Contrast", scores, 2),
        "Twelve checking groups, each with six pairs. Pooled measures the difference error across all pairs. Up counts groups with less error than the cut. Median gives the middle group ratio. Share is the fraction of original squared difference error in the two largest groups at each depth. Trimmed excludes those groups from both sides of the ratio.",
        "",
        *table("File/Step/Pooled/Up/Median/Share/Trimmed", groups, 1),
        *prior.comparisons(trial, trial.old),
        *prior.autonomous(trial),
    ]
