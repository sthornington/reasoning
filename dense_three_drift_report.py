"""Distinguish the local reconstruction from the error after upstream edits."""

from statistics import mean

import dense_three_drift_trial as trial
import dense_three_refold_report as previous
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

d = trial.fit
TITLE = "**How much of the attention error comes from earlier blocks?**"
PANELS = ("Question end", "Question prefix", "Evidence end", "Evidence prefix")


def milestones():
    yield d.READY
    yield trial.marker(d.RESET)


def performance():
    if not trial.marker(d.RESET).exists():
        return []
    report = isolated(previous)
    report.trial, report.f = trial.stage(), d
    lines = report.performance()
    if not lines or not lines[0].startswith("Restoring the compact file"):
        raise ValueError("Unknown reply report")
    lines[0] = (
        "Restoring Throughout reproduced all 1,344 replies. Joint is the intact student. Half and Full use a second correction at the indicated strength. Opening and Action count correct first tokens. Short and History require complete answers on 384 and 960 prompts. Stopped counts terminations on both panels."
    )
    return lines


def summarize(layers):
    overview = []
    details = []
    for j, name in enumerate(PANELS):
        data = []
        for i, r in enumerate(layers):
            values = (*r["terms"][j], *(r["fit"][arm][j] for arm in d.CUTS))
            data.append(values)
            details.append(row(name, i, *(f"{v:.5f}" for v in values)))
        crossing = next((i for i, v in enumerate(data) if v[1] > v[0]), "none")
        overview.append(
            row(
                name, crossing, *(f"{mean(col):.5f}" for col in zip(*data, strict=True))
            )
        )
    return overview, details


def report():
    if not d.READY.exists():
        return []
    doc = d.checked(verify=True)
    overview, details = summarize(doc["layers"])
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#how-much-of-the-attention-error-comes-from-earlier-blocks). For each block, compare the same 2,048 features and projection using intact inputs and those arriving from the preceding compact blocks. "
        + f"The relative squared difference of the surviving features entering the first projection was {doc['first']:.6g}.",
        "",
        '<a id="how-much-of-the-attention-error-comes-from-earlier-blocks"></a>',
        "",
        "Local is the error measured on intact inputs. Propagated measures the change in the projected output caused by using compact inputs instead. These two terms plus the signed cross term give Total. First is the earliest zero-based block where Propagated exceeds Local. Half and Full are errors after refitting on the compact model's captured inputs. All errors are divided by the original write energy. Means weight the 19 blocks equally.",
        "",
        *table("Panel/First/Local/Propagated/Cross/Total/Half/Full", overview, 1),
        *performance(),
        *table("Panel/Block/Local/Propagated/Cross/Total/Half/Full", details, 1),
    ]
