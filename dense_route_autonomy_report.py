"""Paired search and reading scores after verifying both CUDA rollbacks."""

import dense_joint_compact_report as compact
import dense_route_autonomy as a
from dense_channel_report import table
from followups import row
from width_study import read

START = "**Does changing the calculation help complete searches?**"


def changes(x, y):
    return sum(compact.compare({"direct": x}, {"direct": y})["direct"])


def report():
    scores, costs, diffs = [], [], []
    for w in (a.j.NARROW, a.j.WIDE):
        if not all(
            a.marker(w, m, z).is_file() for m in a.ARMS for z in (a.TEST, a.RESET)
        ):
            continue
        import dense_report

        gold = dict(dense_report.teacher()[1])
        ordinary, trial = [], []
        for m in a.ARMS:
            before, _ = a.checked(w, m, a.RESET)
            after, calls = a.checked(w, m, a.TEST)
            ordinary.append(read(a.prior(w, m)))
            trial.append(read(a.marker(w, m, a.TEST)))
            for name, doc in (("default", ordinary[-1]), ("selected", trial[-1])):
                data = doc["data"]
                costs.append(
                    row(
                        w,
                        m,
                        name,
                        doc["config"]["parameters"],
                        doc["config"]["bytes"],
                        f"{sum(data['buffers'].values()):.2f}",
                        f"{sum(data[z]['seconds'] for z in ('first', 'second')):.2f}",
                        *(calls if name == "selected" else (0, 0)),
                        changes(ordinary[-1], doc),
                    )
                )
            for k in ("search", "reading"):
                scores.append(
                    row(
                        w,
                        m,
                        k,
                        len(gold[k]),
                        len(before[k]),
                        len(after[k]),
                        *compact.bridge.retained(before[k], after[k], gold[k]),
                    )
                )
        diffs.append(row(w, changes(*ordinary), changes(*trial)))
    if not scores:
        return []
    return [
        START
        + " [Protocol](ACTIVATIONS.md#does-the-six-layer-calculation-help-autonomous-search). The default server reproduced all 240 trajectories per file on rollback. These are previously used questions. Before and After count correct outcomes, including teacher misses. The last six columns count only cases solved by the teacher.",
        "",
        *table(
            "Width/File/Skill/Teacher/Before/After/Kept before/Kept after/Both/Gained/Lost/Neither",
            scores,
            3,
        ),
        "MiB sums reported server buffers. Seconds sum recorded batch times. Min and max count logged private dispatches per matrix. Changed compares all trajectories to the same file under default computation.",
        "",
        *table(
            "Width/File/Calculation/Parameters/Bytes/MiB/Seconds/Min/Max/Changed",
            costs,
            3,
        ),
        "Number of trajectories differing between Joint and Eight out of 240 under each calculation.",
        "",
        *table("Width/Default/Selected", diffs, 1),
    ]
