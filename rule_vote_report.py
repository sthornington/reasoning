"""Aggregate station decisions without exporting prompts, logits or activations."""

import math
from statistics import mean

import rule_vote_gpu as gpu
from binding_portable import checksum
from followups import row
from width_study import read

r, v, phys, f = gpu.r, gpu.v, gpu.phys, gpu.f
edit, g = r.edit, r.g


def upper(x, y, contrast):
    z = [(a - b) * w for a, b, w in zip(x, y, contrast, strict=True)]
    return math.fsum(z) + 0.1 * math.fsum(map(abs, z))


def bound():
    _, a, b = f.VECTOR.iter_unpack((edit.ROOT / "reference.bin").read_bytes())
    z = [x - y for x, y in zip(a, b, strict=True)]
    if f.VECTOR.pack(*a) != f.VECTOR.pack(
        *(n * h for n, h in zip(*edit.unpack(_original(v.YES)), strict=True))
    ):
        raise ValueError("Mismatched YES row")
    if f.VECTOR.pack(*b) != f.VECTOR.pack(
        *(n * h for n, h in zip(*edit.unpack(_original(v.NO)), strict=True))
    ):
        raise ValueError("Mismatched NO row")
    trace = f.capture_rows(g.TRACE, len(g.inputs()))
    out = []
    for j, name in enumerate(v.SPLITS):
        counts = []
        for i, k in [(2, 0), (1, 3)]:
            u = [
                upper(trace[t + i][:-4], trace[t + k][:-4], z)
                for t in range(72 * j, 72 * (j + 1), 6)
            ]
            counts.extend([sum(a <= 0 for a in u), f"{min(u):.2f}", f"{max(u):.2f}"])
        out.append(row(name, *counts))
    return out


def _original(token):
    import subprocess

    at = int(subprocess.check_output([edit.EXE, v.BASE]))
    with v.BASE.open("rb") as h:
        h.seek(at + token * edit.WIDTH)
        return h.read(edit.WIDTH)


def changed(new, old):
    return [len(new), len(new - old), len(old - new)]


def cross_sets(scores):
    """Choose YES by the actual top token among 131072, including non-verdicts."""
    if len(scores) != 18 * gpu.cross.N:
        raise ValueError("Incomplete subject crossing")
    result = {}
    for j, subject in enumerate(("Wave", "Quake")):
        recs = [scores[n + j * 9 : n + j * 9 + 9] for n in range(0, len(scores), 18)]
        for k, word in ((1, "Below"), (2, "Less than")):
            decisions = [
                g.evidence([row[idx + d] for idx in (0, 3, 6) for d in (0, k)])
                for row in recs
            ]
            relative = [
                f.margin(u[3]) - f.margin(u[0]) - f.margin(u[3 + k]) + f.margin(u[k])
                for u in recs
            ]
            result[subject, word] = (
                {
                    key: {n for n, c in enumerate(decisions) if c[key]}
                    for key in decisions[0]
                },
                mean(relative),
            )
    return result


def cross_rows(sets):
    out = []
    for arm, data in sets.items():
        for key, (idx, margin) in data.items():
            old = sets["parent"][key][0]
            both = (
                data[(key[0], "Below")][0]["six"]
                & data[(key[0], "Less than")][0]["six"]
            )
            ob = (
                sets["parent"][(key[0], "Below")][0]["six"]
                & sets["parent"][(key[0], "Less than")][0]["six"]
            )
            out.append(
                row(
                    arm,
                    *key,
                    f"{margin:.2f}",
                    len(idx["respond"]),
                    len(idx["four"]),
                    *changed(idx["six"], old["six"]),
                    *changed(both, ob),
                )
            )
    return out


def disagree(new, old):
    return sum(f.winner(a) != f.winner(b) for a, b in zip(new, old, strict=True))


def shift(rows, model, prior, cpu):
    out = []
    for name, scores in rows.items():
        if name == "cross":
            continue
        base = prior[name]
        if name in v.SPLITS:
            a, b = r.grid(scores), r.grid(base)
            values = [
                len(a["respond"]),
                *changed(a["four"], b["four"]),
                *changed(a["six"], b["six"]),
            ]
        else:

            def success(values, name=name):
                if name == "histories":
                    return r.pairs(values)
                return r.answers(values, phys.panels()[name])

            values = ["–"] * 4 + changed(success(scores), success(base))
        out.append(row(model, name, *values, disagree(scores, cpu[name])))
    return out


def restored(arm):
    path = edit.ROOT / (arm + "-rollback.bin")
    doc = read(path.with_suffix(".json"))
    if doc["config"] != phys.cfg(arm, "restore", g.inputs()) or doc[
        "trace"
    ] != checksum(path):
        raise ValueError("Stale rollback")
    base = f.capture_rows(g.TRACE, 216)
    if path.stat().st_size != len(g.SAMPLE) * f.CAPTURE.size or f.capture_rows(
        path, len(g.SAMPLE)
    ) != [base[i] for i in g.SAMPLE]:
        raise ValueError("CPU restoration failed")


def report():
    if not r.DONE.is_file():
        return []
    readout = r.checked()
    files = edit.records()["files"]
    fixed = {k: r.parts({p: d[k] for p, d in readout.items()}) for k in r.ARMS}
    rows = []
    for arm, panels in fixed.items():
        rows += shift(panels, "Output " + arm, fixed["parent"], panels)
    for k in edit.ARMS:
        if (edit.ROOT / (k + "-rollback.json")).is_file():
            restored(k)
            rows += shift(
                {panel: phys.checked(k, panel) for panel in phys.PANELS},
                "CPU " + k,
                fixed["parent"],
                fixed[k],
            )
        else:
            pending = {
                panel: phys.checked(k, panel)
                for panel in phys.PANELS
                if phys.marker(k, panel).is_file()
            }
            rows += shift(
                pending, "CPU pending rollback " + k, fixed["parent"], fixed[k]
            )
    crossed = {}
    speed = []
    if gpu.marker("restore").is_file():
        gpu.checked("restore")
        physical = {arm: gpu.checked(arm) for arm in r.ARMS}
        for arm, panels in physical.items():
            rows += shift(panels, "GPU " + arm, physical["parent"], fixed[arm])
            crossed[arm] = cross_sets(panels["cross"])
            speed.append(row(arm, f"{read(gpu.marker(arm))['seconds']:.2f}"))
    result = [
        "### How much could the normalization weights change the comparison?",
        "",
        "For the original CPU vectors and floating point output weights, take the score difference in the required direction between just below and at the threshold. Add 10% of the sum of absolute coordinate contributions. Even if every coordinate changes independently to favor this one comparison, a nonpositive upper bound precludes a strict improvement past zero. This bound excludes runtime quantization of the activations and applies only to a change in the last normalization of at most 10% per weight.",
        "",
        "| Panel | At least blocked /12 | Lowest upper bound | Highest | Below blocked /12 | Lowest upper bound | Highest |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *bound(),
        "",
        "### Can two edited rows recover a comparison?",
        "",
        "The [registered test](ACTIVATIONS.md#can-two-tied-token-rows-carry-a-comparison-across-the-decision-boundary) changes only the six-bit YES and NO rows in the 1.62 GB Low student. Margin fits 48 labeled decisions with 24 tool openings protected. Reverse takes exactly the opposite integer steps. Mean removes the average score preference on the same prompts. All share the unchanged adapter. Each edit saves zero bytes. The final column measures the largest absolute change in the floating point YES minus NO score on the 24 openings after rounding with the earlier activations fixed.",
        "",
        "| Edit | YES codes | NO codes | YES change norm | NO change norm | Largest shift |",
        "|---|---:|---:|---:|---:|---:|",
        *(
            row(
                k,
                *d["changes"],
                *(f"{a:.5f}" for a in d["norm"]),
                f"{d['opening']:.4f}",
            )
            for k, d in files.items()
        ),
        "",
        "Output changes the final scores on the original CPU activations. CPU and GPU rows reread the prompts with both input and output weights changed. Each comparison uses the corresponding parent on the same device. A pending CPU row has completed its panel but still awaits the final reload check for that run. Changed counts winning tokens different from the output intervention on the CPU, so GPU differences can also reflect runtime. Each row uses the top token over the full vocabulary.",
        "",
        "Respond and Four use the preceding station definitions. Complete requires all six decisions for stations, both verdicts on a historical pair or a correct tool name on a single opening. Select was used for fitting. Check and Reworded share twelve other stations. Histories replays 76 pairs the parent supported on earlier searches. Openings tests 48 requests outside the fit. No new tool calls are performed here.",
        "",
        "| Intervention | Panel | Respond | Four | Gained | Lost | Complete | Gained | Lost | Changed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if crossed:
        result.extend(
            [
                "### Does the comparison transfer across subjects and wording?",
                "",
                "Each of [24 new records](ACTIVATIONS.md#does-the-same-edit-react-differently-to-the-wording-and-the-subject) changes in subject, wording and measurement. Contrast is the mean change from just below to exactly at the boundary in the difference between the two questions' YES minus NO scores. Respond requires both questions to move correctly. Six needs answers at all three values. Nine requires both negative wordings and the shared affirmative prompt at all three values. Nine repeats on both wording rows. Gains and losses compare with the same GPU parent.",
                "",
                "| File | Subject | Wording | Contrast | Respond | Four | Six | Gained | Lost | Nine | Gained | Lost |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *cross_rows(crossed),
                "",
                "The GPU runs loaded one exported file at a time and processed 776 independent prompts. Elapsed time covers the probe process including load and trace capture. The unedited file reproduced all 776 final vectors and scores after reloading.",
                "",
                "| File | Seconds |",
                "|---|---:|",
                *speed,
                "",
            ]
        )
    return result
