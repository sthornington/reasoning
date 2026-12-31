"""Contrast local next-layer memory preservation with real decisions after export."""

from statistics import mean

import dense_scale_memory_broad as broad
import dense_scale_memory_confirm as repeat
import dense_scale_memory_trial as trial
import dense_scale_sixteen_report as shared
from dense_channel_report import table
from followups import row

d = trial.d
study = d.study
START = "**Which channel removals change the next attention layer’s memory?**"


def contrasts(items):
    for m in d.ARMS:
        if m in items:
            yield "padded", m
            yield "fit", m
    for n in study.CUTS:
        goal = f"memory{n}"
        for name in ("residual", "scrambled"):
            before = name + str(n)
            if before in items and goal in items:
                yield before, goal
        a, b = f"residual{n}", f"scrambled{n}"
        if a in items and b in items:
            yield a, b
    for method in study.RANKS:
        a, b = (f"{method}{n}" for n in study.CUTS)
        if a in items and b in items:
            yield a, b


def local(fitted, tested, refs):
    budgets, averages, detail, moved = [], [], [], []
    for m in d.ARMS:
        method, n = study.LAYOUT[m]
        ref = refs[m]
        budgets.append(
            row(
                m,
                method,
                n,
                (study.f.GROUPS - n) * study.f.BLOCK,
                ref["parameters"],
                ref["bytes"],
            )
        )
        averages.append(
            row(m, *(f"{mean(z[m][i] for z in tested):.7f}" for i in range(3)))
        )
        for k, z in enumerate(tested):
            detail.append(row(m, k, *(f"{v:.7f}" for v in z[m])))
    for a, b in contrasts(refs):
        if a not in refs or study.LAYOUT[a][1] != study.LAYOUT[b][1]:
            continue
        changes = [len(set(v["keep"][a]) - set(v["keep"][b])) for v in fitted]
        wins = [sum(z[b][i] < z[a][i] for z in tested) for i in range(3)]
        moved.append(row(a, b, sum(changes), sum(x > 0 for x in changes), *wins))
    rollback = max(v["restore"] for v in fitted)
    return [
        START
        + " [Design](ACTIVATIONS.md#does-preserving-the-next-attention-layers-memory-protect-autonomous-reasoning). For each group of 256 channels we subtracted its contribution from the residual at the six sampled positions and recomputed the next attention input. Memory ranks by change in keys and values. Residual uses the normalized vector before those projections. Scrambled permutes the input columns of both projections. Rankings use the same training sample.",
        "",
        "The suffix counts removed groups per layer in each of the first 23 feed-forward branches. Width counts surviving channels per branch. The remaining three layers are intact. Retained groups keep their original order and all their scale bytes. The costs include the sliced adapter.",
        "",
        *table("File/Signal/Removed/Width/Parameters/Bytes", budgets, 2),
        f"Adding each contribution back gave a maximum normalized residual discrepancy of {rollback:.3g} relative to the largest row norm in its layer. The following held errors apply all selected removals together within a layer. They use the original input to each layer, decoded weights and the actual key and value projections before rotation. Each task contributes equally. Within each task, responses and differences each receive half the weight. Lower relative squared error is better.",
        "",
        *table("File/Residual/Key/Value", averages, 1),
        "Swaps counts changed choices across layers. Layers counts branches whose choices differ. The final three columns count layers where To has lower error than From. A tie adds no win.",
        "",
        *table("From/To/Swaps/Layers/Residual/Key/Value", moved, 2),
        "Held local errors per layer.",
        "",
        *table("File/Layer/Residual/Key/Value", detail, 1),
    ]


def routes():
    tools = shared.entry.tools
    panel = trial.experiment().panel(trial.TOOLS)
    if not tools.available(panel):
        return []
    prior = tools.refs()
    docs = {
        "padded": prior["padded"],
        "fit": prior["fit"],
        **tools.tools_for(panel, d.ARMS),
    }
    teacher = shared.entry.dense_report.teacher()[1]["search"]
    shared_cases = teacher & docs["padded"][1][0]["search"]
    rows = []
    for m, (file, (scores, _)) in docs.items():
        stages = tools.route.stages(file, scores)
        for label, subset in (("teacher", teacher), ("shared", shared_cases)):
            values = tools.route.counts(stages, subset)
            if sum(values) != len(subset) or values[-1] != len(
                subset & scores["search"]
            ):
                raise ValueError("Unmatched search")
            rows.append(row(label, m, len(subset), *values))
    return [
        "First failed step on independent searches. Teacher includes all cases solved by the teacher. Shared restricts to those also solved by the uncut student. Later means the second required lookup failed. Extra means another call after all requested evidence. Verdict means a wrong decision despite correct citations.",
        "",
        *table(
            "Set/File/Asked/Source/Key/Early/Bad opening/Later/Extra/Bad finish/Citation/Verdict/Solved",
            rows,
            2,
        ),
    ]


def report():
    if not (d.READY.is_file() and study.TEST.is_file()):
        return []
    refs = d.checked(verify=True)["refs"]
    return [
        *local(study.checked(), study.tested(), refs),
        *shared.decisions((trial,), contrasts),
        *shared.autonomous((trial,), contrasts),
        *routes(),
        *repeat.report(),
        *broad.report(),
    ]
