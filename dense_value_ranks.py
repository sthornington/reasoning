"""Spend a fixed number of value directions using nested station holdouts."""

import math
import sys
from pathlib import Path
from statistics import fmean

import dense_value_write as fit
from binding_portable import checksum
from followups import row
from width_study import read

lesson = fit.lesson
c = lesson.c
RANKS = (0, 4, 8, 12, 16)
BUDGET = lesson.L * fit.K
SELECTED, ROTATED, FLAT, LARGE, FREE = MODES = (
    "selected",
    "rotated",
    "uniform",
    "sixteen",
    "unrestricted",
)
START = "**Is rank four at every layer the best use of 100 directions?**"


def marker(k):
    return lesson.root(k) / "allocation.json"


def cfg(k):
    return {
        "driver": checksum(Path(__file__)),
        "fit": checksum(Path(fit.__file__)),
        "source": read(fit.done(k))["digest"],
        "data": read(lesson.marker(k))["digest"],
        "layout": k,
    }


def allocate(losses, budget=BUDGET, ranks=RANKS):
    # Entries are (total loss, ordered choices), so tuple ordering resolves ties.
    best = {0: (0.0, ())}
    for layer in losses:
        if len(layer) != len(ranks) or any(
            v < 0 or not math.isfinite(v) for v in layer
        ):
            raise ValueError("Incompatible layer costs")
        next_best = {}
        for used, (total, assignment) in best.items():
            for r, loss in zip(ranks, layer, strict=True):
                if used + r > budget:
                    continue
                item = total + loss, (*assignment, r)
                if used + r not in next_best or item < next_best[used + r]:
                    next_best[used + r] = item
        best = next_best
    if budget not in best:
        raise ValueError("Invalid direction budget")
    return list(best[budget][1])


def rotate(assignment):
    if (
        len(assignment) != lesson.L
        or sum(assignment) != BUDGET
        or not set(assignment) <= set(RANKS)
    ):
        raise ValueError("Wrong layer allocation")
    return assignment[12:] + assignment[:12]


def predictions(x, y, held, ranks=RANKS):
    import numpy as np

    design = x.reshape(-1, x.shape[-1]).astype(float)
    target = y.reshape(-1, y.shape[-1]).astype(float)
    g = design @ design.T
    penalty = 0.01 * float(np.trace(g)) / len(g)
    if not 0 < penalty < math.inf:
        raise ValueError("Bad training energy")
    g.flat[:: len(g) + 1] += penalty
    z = np.linalg.solve(g, target)
    q = target.T @ (target - penalty * z)
    _, b = np.linalg.eigh((q + q.T) / 2)
    raw = (held.astype(float) @ design.T) @ z
    # These estimates use float64. Actual exports must be independently evaluated.
    return {
        **{
            r: (raw @ b[:, -r:]) @ b[:, -r:].T if r else np.zeros_like(raw)
            for r in ranks
        },
        FREE: raw,
    }


def loss(target, estimate):
    import numpy as np

    if target.shape != estimate.shape or target.ndim != 3 or target.shape[1] != 7:
        raise ValueError("Wrong positions")
    denom = float(np.sum(target.astype(float) ** 2))
    if not 0 < denom < math.inf:
        raise ValueError("Empty target")
    squares = ((target.astype(float) - estimate) ** 2).sum(axis=(0, 2)) / denom
    if not np.all(np.isfinite(squares)):
        raise ValueError("Nonfinite errors")
    return [
        float(squares.sum()),
        float(squares[:3].sum()),
        float(squares[3:6].sum()),
        float(squares[6]),
        float(squares[2] + squares[5]),
    ]


def decision(v):
    uniform = v[FLAT]["mean"][0]
    best = v[SELECTED]["mean"][0]
    improvement = uniform - v[FREE]["mean"][0]
    up = sum(
        a < b for a, b in zip(v[SELECTED]["stations"], v[FLAT]["stations"], strict=True)
    )
    return (
        best <= 0.95 * uniform and best < v[ROTATED]["mean"][0] and up >= 3,
        improvement > 0 and uniform - v[LARGE]["mean"][0] >= 0.5 * improvement,
        up,
    )


def verify(k, path=None):
    rec = c.load(path or marker(k), cfg(k))
    table = rec["discovery"]
    selection = rec["ranks"]
    if (
        len(table) != lesson.L
        or allocate(table) != selection
        or rotate(selection) != rec["control"]
        or set(rec["scores"]) != set(MODES)
        or list(decision(rec["scores"])) != rec["decision"]
    ):
        raise ValueError("Changed selection or validation")
    for v in rec["scores"].values():
        if (
            len(v["mean"]) != 5
            or len(v["stations"]) != 4
            or not math.isclose(v["mean"][0], sum(v["mean"][1:4]), abs_tol=1e-9)
            or any(not 0 <= x < math.inf for x in [*v["mean"], *v["stations"]])
        ):
            raise ValueError("Wrong held-out comparison")
    return rec


def prepare(k):
    import numpy as np

    if marker(k).exists():
        return verify(k)
    lesson.checked(k)
    fit.verified(k)
    _, data = fit.features(k)
    lengths = [v[0] - v[1] for v in lesson.base.prompts("first")]
    if len(lengths) != 192 or [
        q["identity"] for q in list(lesson.base.cases.cases())[:384]
    ] != [j // 32 for j in range(384)]:
        raise ValueError("Unexpected station order")
    discovery = []
    for j in range(lesson.L):
        _, x, y = fit.unpack(data[:128, j], lengths[:128], True)
        folds = []
        for a, b in ((slice(0, 64), slice(64, 128)), (slice(64, 128), slice(0, 64))):
            pred = predictions(x[a], y[a], x[b])
            folds.append([loss(y[b], pred[r])[0] for r in RANKS])
        discovery.append([fmean(v) for v in zip(*folds, strict=True)])
    ranks = allocate(discovery)
    control = rotate(ranks)
    choices = {
        SELECTED: ranks,
        ROTATED: control,
        FLAT: [4] * lesson.L,
        LARGE: [16] * lesson.L,
        FREE: [FREE] * lesson.L,
    }
    print("Fixed layer budgets before scoring four stations", k, flush=True)
    metrics = {m: [] for m in MODES}
    for j in range(lesson.L):
        _, x, y = fit.unpack(data[:, j], lengths, True)
        pred = predictions(x[:128], y[:128], x[128:])
        for name, allocation in choices.items():
            value = pred[allocation[j]]
            overall = loss(y[128:], value)
            separate = [
                loss(target, estimate)[0]
                for target, estimate in zip(
                    np.split(y[128:], 4), np.split(value, 4), strict=True
                )
            ]
            metrics[name].append(overall + separate)
    scores = {}
    for m, values in metrics.items():
        result = [fmean(v) for v in zip(*values, strict=True)]
        scores[m] = {"mean": result[:5], "stations": result[5:]}
    rec = {
        "discovery": discovery,
        "ranks": ranks,
        "control": control,
        "scores": scores,
        "decision": list(decision(scores)),
    }
    c.save(marker(k), cfg(k), rec, lambda path: verify(k, path))
    print("Verified held-out correction errors", k, rec["decision"], flush=True)


def report():
    rows = []
    for k in lesson.layout.FILES:
        if not marker(k).is_file():
            continue
        record = verify(k)
        passed, bigger, up = record["decision"]
        for name in MODES:
            ranks = {
                FLAT: [4] * 25,
                LARGE: [16] * 25,
                SELECTED: record["ranks"],
                ROTATED: record["control"],
            }.get(name)
            v = record["scores"][name]
            status = {SELECTED: passed, LARGE: bigger}.get(name)
            rows.append(
                row(
                    k,
                    name,
                    sum(ranks) if ranks else "—",
                    sum(r > 0 for r in ranks) if ranks else "—",
                    *(f"{x:.5f}" for x in v["mean"]),
                    up if name == SELECTED else "—",
                    "—" if status is None else "yes" if status else "no",
                )
            )
    if not rows:
        return []
    return [
        START
        + " [Allocate after two reciprocal four-station fits](ACTIVATIONS.md#is-uniform-rank-a-bottleneck-in-transferring-attention-values). Error divides squared error by total target energy per layer on four other fitting stations. Difference, mean and guard sum to total. Final overlaps those contributions. Up counts stations improved over uniform. Selected requires five percent lower error, a win over rotation and gains at three stations. Sixteen must remove half the error gap to unrestricted ridge. These are activation errors on donor-assisted inputs.",
        "",
        "| File | Allocation | Rank sum | Layers | Error | Difference | Mean | Guard | Final | Up | Pass |",
        "|---|---|" + "---:|" * 8 + "---|",
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    for k in lesson.layout.FILES:
        yield Work(
            "value-ranks-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--value-ranks", k),
            (lesson.marker(k), fit.done(k)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare(sys.argv[1])
