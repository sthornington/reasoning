"""Report the causal impact of the fitted first position without exporting records."""

from collections import defaultdict

import dense_route_boundary_report as r
import dense_route_start_probe as z
from dense_channel_report import table
from followups import row

v = z.v
START = "**Does restoring the first position reduce downstream error?**"
ARMS = (v.FIT, z.FIX, z.ONLY)


def contrast(items, work):
    if not items:
        raise ValueError("Empty contrast")
    errors = {
        arm: [r.ratio(items, arm, i, j, work) for _, i, j in r.COLS[-2:]]
        for arm in ARMS
    }
    if min(errors[v.FIT]) <= 0:
        raise ValueError("Zero error in original fit")
    fractions = [b / a for a, b in zip(errors[v.FIT], errors[z.FIX], strict=True)]
    flips = [
        sum(item[k][-1] != item[m][-1] for item in items)
        for k, m in ((v.FIT, v.JOINT), (z.FIX, v.FIT), (z.ONLY, v.JOINT))
    ]
    return errors, fractions, flips


def measures(meta, data):
    groups = defaultdict(list)
    for (domain, _, mode, _), rec in zip(meta, data, strict=True):
        groups[domain, mode].append(rec)
    return {key: contrast(values, key[0] in r.WORK) for key, values in groups.items()}


def report():
    panels, results = [], []
    for w in (v.a.NARROW, v.a.WIDE):
        if not z.marker(w).is_file():
            continue
        meta, data, elapsed = z.checked(w)
        tests = []
        for (task, mode), (errors, ratios, flips) in measures(meta, data).items():
            if task in ("work", "tool"):
                tests.append(max(ratios) <= 0.5)
            results.append(
                row(
                    w,
                    task,
                    mode,
                    *(f"{x:.5g}" for arm in ARMS for x in errors[arm]),
                    *(f"{x:.5g}" for x in ratios),
                    *flips,
                )
            )
        if len(tests) != 4:
            raise ValueError("Incomplete prompt contrasts")
        panels.append(
            row(
                w,
                len(data),
                len(v.repeats(len(data))),
                f"{elapsed:.2f}",
                sum(tests),
                len(tests),
            )
        )
    if not panels:
        return []
    return [
        START
        + " [Intervention](ACTIVATIONS.md#does-the-shared-start-account-for-the-downstream-error). Use each of the six groups of 64 archived histories. At layer 2, Fixed restores the Joint start in the fitted file. Only places the fitted start into Joint and leaves every other position alone. All seven unchanged conditions reproduced their archived measurements exactly. Seconds include repeats. Passed requires the restoration to halve both final errors for a prompt family and ending. Partial and complete work are reported separately.",
        "",
        *table("Width/Histories/Repeated/Seconds/Passed/Tested", panels, 1),
        "State and logits use the squared errors and targets from the paired intervention. The two ratios divide Fixed by Fit. Values below one favor restoration. The last three counts compare first choices in Fit against Joint, Fixed against Fit, and Only against Joint. These counts measure changes in the leading token within a fixed history.",
        "",
        *table(
            "Width/Task/Ending/Fit state/Fit logits/Fixed state/Fixed logits/Only state/Only logits/State ratio/Logit ratio/Fit changes/Fixed changes/Only changes",
            results,
            3,
        ),
    ]
