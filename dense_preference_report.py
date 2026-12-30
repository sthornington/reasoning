"""Compare bias correction and interaction edits on separate fresh wordings."""

import dense_cross_report as r
import dense_preference as p
from followups import row


def report():
    if not p.marker(p.PLAIN).is_file():
        return []
    cfg = p.checked()
    data = {}
    resources = []
    for k in p.ORDER:
        if not p.marker(k).is_file():
            break
        v = p.verified(k)
        data[k] = [s[0] - s[1] for _, _, s in v["rows"]]
        info = cfg.get(k, {})
        if k == p.PATCH:
            info = p.t.fit.checked()["files"][k]
        resources.append(
            row(k, info.get("params", 0), info.get("bytes", 0), f"{v['seconds']:.2f}")
        )
    lines = [
        "### Can the model correct a common preference on its own?",
        "",
        "The [self-distillation experiment](ACTIVATIONS.md#can-a-single-question-reveal-the-models-shared-preference) learns from groups of four balanced questions. At evaluation each case is answered alone. Compact is the unedited 1.38 GB student. Transfer uses only the earlier layer 20 edit. Solo learns the compact model's average preference. Both learns the preference after adding the interaction edit. Shuffle reassigns these targets across groups. Reopen removes all edits. Times include loading the file and running 512 immediate decisions. Parameters and bytes here are additions to the compact base.",
        "",
        "| File | Added parameters | Added bytes | Seconds |",
        "|---|---:|---:|---:|",
        *resources,
        "",
        "Each panel has 128 decisions, with 32 per domain. Calibration was used for fitting. Familiar uses different cases in the same styles. First and Second are separate new wordings. Gains and losses compare with the original compact model. Ordered means both true cases score higher than both false ones. Groups requires all four decisions correct. Offset averages the absolute value of each group's mean YES minus NO score. It is measured after inference.",
        "",
    ]
    for j, (split, items) in enumerate(p.items().items()):
        lines.extend(
            [
                "| "
                + split.capitalize()
                + " | Domain | Right | Gained | Lost | Ordered | Groups | Gained groups | Lost groups | Offset |",
                "|---|---|" + "---:|" * 8,
            ]
        )
        scores = {k: vals[j * p.N : (j + 1) * p.N] for k, vals in data.items()}
        for k, vals in scores.items():
            for d, ix in r.panels(items):
                if d != r.ALL and split in (p.FIT, p.SAME):
                    continue
                offset, _ = r.recenter([vals[i] for i in ix])
                lines.append(
                    row(
                        k,
                        d,
                        *r.comparison(items, ix, vals, scores[p.PLAIN])[2:],
                        f"{offset:.3f}",
                    )
                )
        lines.append("")
    return lines
