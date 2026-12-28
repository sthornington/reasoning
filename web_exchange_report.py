"""Compare web-opening bias with the same changes across evidence states."""

import preserve_report as pr
import web_exchange as w
from followups import row
from width_study import read


def report():
    if not w.DONE.exists():
        return []
    record = w.verify(read(w.DONE), *w.inputs())
    snapshots = []
    effects = []
    probes = []
    for label in w.LABELS:
        panel = record["scores"][label]
        stats = w.outcomes(panel)
        changes, paired = w.deltas(panel)
        for k in w.FILES:
            x, y, a, b = stats[k]
            snapshots.append(row(label, w.t.FILES[k], f"{x:.3f}", f"{y:.3f}", a, b))
        for name, (a, b) in zip(
            ("Layer 7", "Layer 25", "Both", "Interaction"), changes, strict=True
        ):
            effects.append(row(label, name, f"{a:+.3f}", f"{b:+.3f}", f"{a - b:+.3f}"))
        for name, (a, b, c, d), (start, end, moved) in zip(
            ("Local cut", "Layer 7"),
            paired,
            ((w.s.BASE, w.LATE, "base-paired"), (w.EARLY, w.BOTH, "early-paired")),
            strict=True,
        ):
            preserved = sum(
                y > x and z - x >= 0.75 * (y - x)
                for (x, _), (y, _), (z, _) in zip(
                    panel[start], panel[end], panel[moved], strict=True
                )
            )
            probes.append(
                row(
                    label,
                    name,
                    f"{a:+.3f}",
                    f"{b:+.3f}",
                    f"{c:+.3f}",
                    f"{d:+.3f}",
                    "Yes" if a > 0 and b >= 0.75 * a else "No",
                    preserved,
                )
            )
    lines = [
        "### Do two shared exchanges teach a conditional request?",
        "",
        "The [two-by-two experiment](ACTIVATIONS.md#do-two-shared-exchanges-teach-a-conditional-request) crosses the same changes at layers 7 and 25. The tool subset has both. A distractor requires a web request. The matching observation requires an answer. Each score is the mean log odds of a web opening against database and answer tokens. The counts use the winning token across the full vocabulary. Wording and card order change on the second panel. The twelve exhibits recur.",
        "",
        "| Panel | Model | Distractor | Matching | Web with distractor /24 | Web with match /24 |",
        "|---|---|---:|---:|---:|---:|",
        *snapshots,
        "",
        "Changes relative to the local cut. Interaction is the extra change after subtracting the two individual effects from the combined effect. The gap measures preference for requesting the missing observation over requesting a measurement already supplied.",
        "",
        "| Panel | Change | Distractor | Matching | Change in gap |",
        "|---|---|---:|---:|---:|",
        *effects,
        "",
        "Transfer the last projection's change to the same question with the opposite evidence. Compare the mean shift and change in gap when that change comes from the actual input or the paired question. Retained tests whether the paired shift retains at least three quarters of a positive original mean shift. The last column applies the same test to each prompt separately.",
        "",
        "| Panel | Starting point | Actual mean | Paired mean | Actual gap change | Paired gap change | Retained | Prompts /48 |",
        "|---|---|---:|---:|---:|---:|---|---:|",
        *probes,
        "",
        "The exported weights act independently on the original catalog. No activations are supplied during generation. Pairs require both comparison directions.",
        "",
        "| Tokens | File | Web | Database | Answer | Invalid | Cutoff | Right | Done | Pairs /60 | Reading /24 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *pr.actions(["teacher", *w.FILES]),
        "",
    ]
    tasks, costs = pr.ap.deployed.comparisons(w.s.BASE, w.FILES)
    if tasks:
        lines += [
            "Gained and lost count changes among the reference successes compared with the local cut. All lost includes cases the reference missed.",
            "",
            "| Panel | Model | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *tasks,
            "",
            "| Panel | Model | Runtime buffers MiB | Total batch seconds |",
            "|---|---|---:|---:|",
            *costs,
            "",
        ]
    return lines
