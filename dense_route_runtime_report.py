"""Only aggregate results from the private on-demand CUDA computation."""

import dense_route_consensus as consensus
import dense_route_precision_report as r
import dense_route_runtime as u
from dense_channel_report import table
from followups import row

v = u.v
START = "**Can the original files keep a weak edit small?**"


def report():
    costs, series, choices, pairs = [], [], [], []
    panels = []
    for w in (v.a.NARROW, v.a.WIDE):
        if not u.marker(w).is_file():
            continue
        meta, base, trial, sec = u.checked(w)
        pairs.extend(row(w, *z) for z in r.paired(meta, base, trial))
        # Reuse the already verified ordinary trace to decode the stored
        # float32 control and match decisions history by history.
        other, _, expanded, _ = u.s.checked(w)
        if meta != other:
            raise ValueError("Mismatched precision panel")
        panels.append((meta, base, expanded, trial))
        old = list(r.contrast(meta, base, expanded))
        same = 0
        for reference, observed in zip(old, r.contrast(meta, base, trial), strict=True):
            if reference[:4] != observed[:4]:
                raise ValueError("Unpaired numerical control")
            domain, mode, point = observed[:3]
            if point == "F8" and observed[5] < 0.5:
                same += 1
            series.append(
                row(
                    w,
                    domain,
                    mode,
                    point,
                    *(
                        f"{z:.6g}"
                        for z in (
                            observed[3],
                            reference[4],
                            observed[4],
                            observed[5],
                            observed[6],
                            reference[7],
                            observed[7],
                        )
                    ),
                )
            )
        for label, source in (("original", base), ("expanded", expanded)):
            for z in r.transitions(meta, source, trial):
                choices.append(row(w, label, *z))
        calls = u.observed(u.marker(w).with_suffix(".log"))
        size = sum(x.stat().st_size for x in v.u.files(w, v.u.RESTORE))
        identical = (
            u.marker(w).with_suffix(".bin").read_bytes()
            == u.s.marker(w).with_suffix(".bin").read_bytes()
        )
        costs.append(
            row(
                w,
                size,
                u.cuda.LIB.stat().st_size,
                len(trial),
                f"{sec:.2f}",
                *calls,
                same,
                "yes" if identical else "no",
            )
        )
    if not costs:
        return []
    return [
        START
        + " [Procedure](ACTIVATIONS.md#can-we-test-the-multiplication-path-without-increasing-model-size). The original model and adapter stay on disk. Library bytes show the separate test backend. Min and max count recorded dispatches per matrix at the 42 sites. Timing includes instrumentation and repeated histories. Passed counts conditions where the ratio at the end of layer 8 fell below half the original. Identical compares the entire binary record with the expanded run, including repeats. Identical measurements count as one arithmetic result.",
        "",
        *table(
            "Width/File bytes/Library bytes/Histories/Seconds/Min/Max/Passed/Identical",
            costs,
            1,
        ),
        *r.paired_table(pairs),
        "Each row compares the indicated reference with the on-demand calculation. Changed counts all differences in leading choice, including changes between two incorrect actions. Before and after count direct correct actions only.",
        "",
        *table(
            "Width/Reference/Task/Ending/Edit/N/Changed/Before/After/Gained/Lost",
            choices,
            5,
        ),
        "Weak gives squared displacement from Joint relative to the full edit. Ratio divides the on-demand value by the original. Fit gives target error divided by the distance between endpoints, using squared distances throughout. Each calculation uses its own baselines.",
        "",
        *table(
            "Width/Task/Ending/Point/Original weak/Expanded weak/Runtime weak/Ratio/Original fit/Expanded fit/Runtime fit",
            series,
            4,
        ),
        *consensus.report(panels),
    ]
