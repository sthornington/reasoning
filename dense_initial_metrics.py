"""Compare a weight edit against the first-position causal patch."""

import math
from pathlib import Path

import dense_position_metrics as m
from binding_portable import checksum
from width_study import read

t, n, e, c = m.t, m.n, m.e, m.c
f = t.initial
DONE = f.ROOT / "agreement.json"


def config():
    return {
        "program": checksum(Path(__file__)),
        "original": read(m.file(m.PROBE))["digest"],
        "fits": read(f.DONE)["digest"],
        "traces": [
            read(t.marker(k, arm, t.v.TRACE))["digest"]
            for k in e.LAYOUTS
            for arm in t.INITIAL
        ],
    }


def checked(dest=DONE):
    data = c.load(dest, config())
    previous = m.checked(m.PROBE)
    if set(data) != set(e.LAYOUTS):
        raise ValueError("Missing layouts")
    for k, items in data.items():
        if set(items) != set(t.INITIAL):
            raise ValueError("Missing intervention")
        for arm, groups in items.items():
            if set(groups) != set(m.SETS):
                raise ValueError("Missing comparison")
            for name, vals in groups.items():
                if (
                    len(vals) != 4
                    or not all(math.isfinite(x) for x in vals)
                    or vals[0] > 1
                    or min(vals[1:]) < 0
                ):
                    raise ValueError("Invalid score")
                if arm == t.RESTORE and vals != previous[k][n.RESET][name]:
                    raise ValueError("Changed reference")
    return data


def transfers(data):
    return all(
        scores[f.PROTECT][g][0] >= 0.75
        and scores[f.PROTECT][g][0] > scores[f.SHAM][g][0]
        for scores in data.values()
        for g in m.SETS
    )


def run():
    if DONE.exists():
        return checked()
    cfg = config()
    m.checked(m.PROBE)
    parent = m.trace(m.PROBE, n.WIDE, n.WIDE)
    data = {}
    for k in e.LAYOUTS:
        original = m.trace(m.PROBE, k, n.ON)[0]
        first = m.trace(m.PROBE, k, n.FIRST)[0]
        data[k] = {}
        for arm in t.INITIAL:
            deployed = m.trace(m.REFIT, k, arm)
            data[k][arm] = m.score(parent, original, first, deployed)
            print(k, arm, data[k][arm], flush=True)
    c.save(DONE, cfg, data, checked)


def job():
    from campaign import Work

    return Work(
        "initial-agreement",
        DONE,
        ("./torch-run", "dense_initial_metrics.py"),
        (m.file(m.PROBE), t.marker(e.LAYOUTS[-1], t.RESTORE, t.v.TRACE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
