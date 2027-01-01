"""Distinguish information from a particular donor from the direction of the answer code."""

import dense_scale_factor_patch_report as prior
import dense_scale_factor_specificity as study
from dense_channel_report import table
from followups import row

TITLE = "**Does the intervention require the corresponding donor?**"


def verdict(counts):
    return [
        all(
            counts["copy"][i] > max(counts["foreign"][i], counts["average"][i])
            for i in (1, 2)
        ),
        counts["double"][1] > counts["before"][1] > counts["erase"][1],
    ]


def report():
    summary, conditions = [], []
    results = []
    for name in study.p.PANELS:
        if not study.marker(study.TARGET, name).is_file():
            continue
        qs = study.tr.questions(name)
        data = study.checked(study.TARGET, name)
        counts = {}
        for arm, slot in zip(study.ORDER, study.p.native.ARMS, strict=True):
            if arm in ("self", "back"):
                continue
            score, top, out, pos, avg = prior.evaluate(qs, data, slot)
            counts[arm] = list(map(len, score))
            summary.append(
                row(name, arm, pos, f"{avg:.5f}", *counts[arm], *map(len, top), out)
            )
        results.append(verdict(counts))
        conditions.append(row(name, *("pass" if ok else "fail" for ok in results[-1])))
    if not summary:
        return []
    if len(results) == 2:
        conditions.append(
            row(
                "both",
                *("pass" if all(v) else "fail" for v in zip(*results, strict=True)),
            )
        )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-layer-22-need-the-interaction-from-this-specific-question). Copy must reproduce the original injected interaction scores exactly. Foreign uses a different problem family with the same answer code. Average uses the mean difference from training at that code. Double and Erase change the recipient interaction alone. Length gives the recipient the norm of the padded model's interaction. All six require related questions. Scores count first tokens.",
        "",
        *table(
            "Draw/Condition/Positive/Mean/Signs/Pairs/Sets/Top/Top pairs/Top sets/Outside",
            summary,
            2,
        ),
        "Specific requires Copy to beat Foreign and Average on both complete sets and reversals. Existing requires more reversals with Double and fewer with Erase than before.",
        "",
        *table("Draw/Specific/Existing", conditions, 3),
    ]
