"""Separately score single-prompt replies and the privileged crossed intervention."""

from collections import Counter
from statistics import median

import dense_three_boundary_score as score
import dense_three_roles as trial
from dense_channel_report import table
from followups import row

TITLE = "**Can we separate record selection from sensitivity to either number?**"
ANCHOR = "can-we-separate-record-selection-from-sensitivity-to-either-number"


def milestones():
    yield trial.stage(trial.RESTORE).marker(trial.PANEL, trial.RESTORE)


def signals(qs, source):
    groups = {}
    for q, (mean, _, effect) in zip(qs, trial.project(qs, source), strict=True):
        if q.limit != 1 or q.query or q.left != 1 or q.right:
            continue
        align = (1 if q.direction else -1) * (-1 if q.code == "ba" else 1)
        groups.setdefault(q.kind, []).append((align * effect, abs(mean)))
    rows = []
    for family in trial.control.cases.FAMILIES:
        pairs = groups[family]
        if len(pairs) != 48:
            raise ValueError("Missing selection contrast")
        rows.append(
            row(
                family,
                len(pairs),
                sum(effect > 0 for effect, _ in pairs),
                sum(effect > bias for effect, bias in pairs),
                f"{median(e for e, _ in pairs):.5f}",
                f"{median(b for _, b in pairs):.5f}",
            )
        )
    return rows


def compare(qs, data):
    if tuple(data) != trial.ORDER[:-1]:
        raise ValueError("Incomplete selection interventions")
    rows = []
    original = {}
    for arm, replies in data.items():
        stats = score.comparisons(
            qs, [txt if tok[-1] == 2 else "" for tok, txt in replies]
        )
        for family, tests in stats.items():
            for key in score.LABELS:
                values = tests[key]
                hits = {u for u, v in values.items() if v == "correct"}
                base = original.setdefault((family, key), hits)
                changes = Counter()
                for diff, change in ((hits - base, 1), (base - hits, -1)):
                    for u in diff:
                        uid = u[0] if key in score.PAIRS else u
                        changes[uid[1]] += change
                if sum(changes.values()) != len(hits) - len(base):
                    raise ValueError("Bad world grouping")
                rows.append(
                    row(
                        arm,
                        family + " " + key,
                        len(values),
                        len(hits),
                        sum(v == "invalid" for v in values.values()),
                        len(hits - base),
                        len(base - hits),
                        sum(n > 0 for n in changes.values()),
                        sum(n < 0 for n in changes.values()),
                    )
                )
    return rows


def report():
    if not next(milestones()).is_file():
        return []
    trial.stage(trial.RESTORE).checked(trial.PANEL, trial.RESTORE)
    qs = trial.control.cases.questions()
    data = {
        arm: trial.stage(arm).checked(trial.PANEL, arm)[0] for arm in trial.ORDER[:-1]
    }
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#"
        + ANCHOR
        + "). Only Native answers from a single prompt. All interventions use the requested record’s identity and seven additional measurements. The original weights, replies and signals were restored.",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Middle cutoff only. A positive selection effect favors the requested record after accounting for the rule and answer code. Larger counts positive effects exceeding the absolute mean signal. Effect and absolute mean are medians. These values precede generation.",
        "",
        *table(
            "Family/Groups/Positive/Larger/Effect/Absolute mean",
            signals(qs, trial.reference()[1]),
            1,
        ),
        "Common retains the group mean and shared response to the numbers. Select and Opposite include the measured selection effect with opposite signs. Boost and Invert multiply it by eight. A pair requires two correct replies. Gains and losses compare to Native. Better and Worse count scenarios with a net change out of eight per family. Each metric uses overlapping questions.",
        "",
        *table(
            "Signal/Test/Total/Correct/Invalid/Gained/Lost/Better/Worse",
            compare(qs, data),
            2,
        ),
    ]
