"""Measure causal effects by position, then compare unpatched deployments."""

import math
from pathlib import Path
from statistics import mean

import dense_position_trial as t
from binding_portable import checksum
from width_study import read

n, e, c = t.n, t.e, t.c
PROBE, REFIT = STAGES = ("patch", "refit")
SETS = ("check", "reasoning")
SPLITS = (slice(256), slice(256, n.N))


def ratio(err, reference):
    import numpy as np

    a = float(np.sum(err**2, dtype="d"))
    b = float(np.sum(reference**2, dtype="d"))
    if not b > 0 or not math.isfinite(a + b):
        raise ValueError("Invalid residual or zero reference")
    return a / b


def reasoning(ref, error):
    """Normalize separately in each of seven domains in each draw."""
    if ref.ndim != 2 or len(ref) != 224 or ref.shape != error.shape:
        raise ValueError("Missing cases")

    def group(x):
        return x.reshape(14, 16, -1)

    def delta(x):
        return x[::2] - x[1::2]

    groups = list(zip(group(error), group(ref), strict=True))
    return [
        mean(ratio(a, b) for a, b in groups),
        mean(ratio(delta(a), delta(b)) for a, b in groups),
    ]


def score(parent, on, off, trial):
    results = {}
    for name, sl in zip(SETS, SPLITS, strict=True):
        target, end = (x[sl] for x in parent)
        attention, current = (x[sl] for x in trial)
        loss = t.p.f.losses if name == SETS[0] else reasoning
        results[name] = [
            1 - ratio(attention - off[sl], on[sl] - off[sl]),
            ratio(attention - target, target),
            *loss(end, current - end),
        ]
    return results


def file(stage):
    if stage not in STAGES:
        raise ValueError("Unknown stage")
    return n.ROOT / ("metrics-" + stage + ".json")


def arms(stage):
    return n.MODES[1:] if stage == PROBE else t.ARMS


def marker(stage, k, arm):
    return n.marker(k, arm) if stage == PROBE else t.marker(k, arm, t.v.TRACE)


def sources(stage):
    yield PROBE, n.WIDE, n.WIDE
    for k in e.LAYOUTS:
        if stage == REFIT:
            for arm in (n.OFF, n.ON):
                yield PROBE, k, arm
        for arm in arms(stage):
            yield stage, k, arm


def config(stage):
    return {
        "stage": stage,
        "source": checksum(Path(__file__)),
        "seal": read(n.SEAL)["digest"],
        "states": [read(marker(*key))["digest"] for key in sources(stage)],
    }


def trace(stage, k, arm):
    import numpy as np

    if stage == PROBE:
        n.checked(k, arm)
    else:
        t.checked(t.arm_name(k, arm), t.v.TRACE)
    raw = np.memmap(
        marker(stage, k, arm).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(n.N, n.STRIDE // 4),
    )
    return tuple(
        raw[:, j * 3072 : (j + 1) * 3072].astype("d") for j in (n.SITE + 1, 51)
    )


def checked(stage, path=None):
    data = c.load(path or file(stage), config(stage))
    if set(data) != set(e.LAYOUTS):
        raise ValueError("Incomplete layouts")
    for k, records in data.items():
        if set(records) != set(arms(stage)):
            raise ValueError("Incomplete arms")
        for arm, rows in records.items():
            if set(rows) != set(SETS):
                raise ValueError("Incomplete panels")
            for values in rows.values():
                if (
                    len(values) != 4
                    or not all(math.isfinite(x) for x in values)
                    or values[0] > 1
                    or min(values[1:]) < 0
                ):
                    raise ValueError("Invalid metrics")
        for group in SETS:
            if records[n.OFF][group][0] != 1 or records[n.RESET][group][0] != 0:
                raise ValueError("Inexact baseline")
        if stage == PROBE:
            if records[n.OFF] != records[n.ALL] or records[n.ON] != records[n.RESET]:
                raise ValueError("Inexact restoration")
        else:
            original = checked(PROBE)[k]
            for arm in (n.OFF, n.RESET):
                if original[arm] != records[arm]:
                    raise ValueError("Changed control")
    return data


def meets_position(data):
    return all(
        scores[n.BEFORE][g][0] >= 0.75 and scores[n.BEFORE][g][0] > scores[n.LAST][g][0]
        for scores in data.values()
        for g in SETS
    )


def improves(data):
    return all(
        scores[t.f.ALL][g][j] < scores[control][g][j]
        for scores in data.values()
        for g in SETS
        for j in (2, 3)
        for control in (t.f.ZERO, n.RESET)
    )


def run(stage):
    dest = file(stage)
    if dest.exists():
        return checked(stage)
    n.sealed()
    tasks = t.v.h.dataset()[0][0]
    if any(len({q.domain for q in tasks[i : i + 16]}) != 1 for i in range(0, 224, 16)):
        raise ValueError("Invalid domain ordering")
    cfg = config(stage)
    parent = trace(PROBE, n.WIDE, n.WIDE)
    data = {}
    for k in e.LAYOUTS:
        ref = {arm: trace(PROBE, k, arm) for arm in (n.OFF, n.ON)}
        data[k] = {}
        for arm in arms(stage):
            trial = ref[arm] if stage == PROBE and arm in ref else trace(stage, k, arm)
            data[k][arm] = score(parent, ref[n.ON][0], ref[n.OFF][0], trial)
            print(k, arm, data[k][arm], flush=True)
    c.save(dest, cfg, data, lambda path: checked(stage, path))


def job(stage):
    from campaign import Work

    deps = [marker(stage, e.LAYOUTS[-1], n.RESET)]
    if stage == REFIT:
        deps.append(file(PROBE))
    return Work(
        "position-metrics-" + stage,
        file(stage),
        ("./torch-run", "dense_position_metrics.py", stage),
        tuple(deps),
    )


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
