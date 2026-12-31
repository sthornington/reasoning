"""Report curvature reconstruction and live tests of frozen channel sets."""

import dense_curve_hold as hold
import dense_cutoff_clamp_report as clamp
from followups import row

rank = hold.rank
m = rank.m
START = "**Can 32 channels account for the reversal?**"


def useful(ordinary, fixed, selection, control):
    def votes(v):
        return sum(v[4:6])

    return (
        ordinary[6] > fixed[6]
        and 2 * (ordinary[6] - selection[6]) >= ordinary[6] - fixed[6]
        and votes(selection) > votes(ordinary)
        and selection[6] < control[6]
        and votes(selection) > votes(control)
    )


def prefer(greedy, size):
    return greedy[6] < size[6] and sum(greedy[4:6]) >= sum(size[4:6])


def records(panel):
    inputs = rank.p.direct.source(panel).data.checked()
    fresh = hold.checked(panel)
    reference = hold.prior.checked(panel, rank.p.ARM)
    if reference["unchanged"] != fresh["unchanged"]:
        raise ValueError("Different originals")
    pred = rank.p.direct.checked(panel)[rank.p.ARM]
    scores = {k: m.outcomes(inputs, rows) for k, rows in reference.items()}
    normal, full = clamp.contrasts(scores)
    groups = {"normal": normal, "all": full}
    for method in rank.RULES:
        groups[method] = {
            "unchanged": scores["unchanged"],
            **{
                k: m.outcomes(inputs, fresh[method + " " + k])
                for k in ("zero", "double")
            },
        }
    return inputs, groups, pred


def report():
    if not rank.marker(rank.ORIG).exists():
        return []
    choices = rank.checked(rank.ORIG)["choices"]
    overlap = len(set(choices["greedy"]) & set(choices["size"]))
    estimates, checks, accuracy = [], [], []
    wins = {k: [] for k in ("greedy", "size", "prefer")}
    for panel in rank.audit.PANELS:
        if not rank.marker(panel).exists():
            continue
        for j, e in enumerate(rank.checked(panel)["scores"]):
            estimates.append(
                row(panel, j + 1, *(f"{e[k] * 100:.3f}%" for k in (*rank.RULES, "all")))
            )
        if not hold.marker(panel).exists():
            continue
        inputs, groups, pred = records(panel)
        for j in (0, 1):
            ids = m.group(inputs, j, "same")
            d = {
                k: rank.p.direct.compare(pred[j * 128 : (j + 1) * 128], g, ids)
                for k, g in groups.items()
            }
            wins["prefer"].append(prefer(d["greedy"], d["size"]))
            for k in ("greedy", "size"):
                wins[k].append(useful(d["normal"], d["all"], d[k], d["random"]))
            for k, v in d.items():
                passed = ("yes" if wins[k][-1] else "no") if k in wins else "—"
                checks.append(row(panel, j + 1, k, *v[4:], sum(v[4:6]), passed))
            for kind in m.KINDS:
                idx = m.group(inputs, j, kind)
                for k, v in groups.items():
                    baseline = v["unchanged"]
                    accuracy.append(
                        row(
                            panel,
                            j + 1,
                            kind,
                            k,
                            len(idx),
                            sum(baseline[i][0] for i in idx),
                            *clamp.changes(v["zero"], baseline, idx),
                            *clamp.changes(v["double"], baseline, idx),
                        )
                    )
    lines = [
        START
        + f" [Sort 4,864 feed-forward channels by the second difference of their outputs](ACTIVATIONS.md#can-a-small-set-of-channels-explain-the-reversal). Only the first eight original stations determine the ranking. Greedy fits the observed change across all ten digit scores. Size takes the largest separate effects. They share {overlap} of 32 channels. Random uses a fixed seed. The table reports squared error divided by the squared size of the measured change. Lower is better. All includes every channel and shows residual error from the reconstruction.",
        "",
        "| Panel | Set | Greedy | Size | Random | All |",
        "|---|---:|---:|---:|---:|---:|",
        *estimates,
        "",
    ]
    if checks:
        status = (
            "The second panel is pending."
            if len(wins["prefer"]) != 4
            else f"Greedy passed in {sum(wins['greedy'])} of four sets. Size passed in {sum(wins['size'])}. Greedy beat Size under the joint criterion in {sum(wins['prefer'])} sets."
        )
        lines.extend(
            [
                "The live test holds just the selected channels at their original values. Zero and Double count correct sign predictions out of 128. Same counts histories where both perturbations moved the margin in the same direction. Pass requires reducing the excess over All by at least half, improving total sign predictions and beating Random on both measures. "
                + status,
                "",
                "| Panel | Set | Held | Zero | Double | Same | Total | Pass |",
                "|---|---|---|---:|---:|---:|---:|---|",
                *checks,
                "",
                "Original counts correct digits with the supplied answer prefix. Gains and losses compare each intervention with that original result.",
                "",
                "| Panel | Set | Kind | Held | N | Original | Zero | Gains | Losses | Double | Gains | Losses |",
                "|---|---|---|---|" + "---:|" * 8,
                *accuracy,
                "",
            ]
        )
    return lines
