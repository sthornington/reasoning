"""Localize cumulative loss of matched response magnitude and direction."""

import math
from pathlib import Path

import dense_scale_cut_trace as t
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from width_study import read

j, c, f = t.j, t.c, t.f
SCRIPT = Path(__file__)
READY = t.ROOT / "profile.json"
MODES = (c.BASE, *f.MODES)
START = "**Where does the response to a changed premise turn away from the reference?**"


def config():
    return {
        "driver": checksum(SCRIPT),
        "recorder": checksum(t.SCRIPT),
        "traces": {m: read(t.stage().marker(m))["digest"] for m in MODES},
    }


def metrics(reference, after):

    x = reference.astype(float).ravel()
    y = after.astype(float).ravel()
    base = x @ x
    length = y @ y
    if not base > 0 or not length > 0 or not math.isfinite(base + length):
        raise ValueError("Degenerate response")
    return [float(x @ y / base), math.sqrt(length / base)]


def checked(file=READY):
    rows = j.c.load(file, config())
    if set(rows) != set(f.MODES):
        raise ValueError("Missing curve")
    for arm in rows.values():
        if len(arm) != 52 or any(len(panel) != 3 for panel in arm):
            raise ValueError("Incomplete layer series")
        for panel in arm:
            for projected, length in panel:
                if (
                    not math.isfinite(length)
                    or not 0 < length
                    or not abs(projected) <= length + 1e-10
                ):
                    raise ValueError("Invalid projection")
    return rows


def run():
    import numpy as np

    if READY.exists():
        return checked()
    cfg = config()
    z = t.stage()
    for m in MODES:
        z.checked(m, verify=True)
    panels = [t.s.study()[t.s.TEST], t.rep.x.panel().study()[t.s.TEST]]
    parts = [f.partitions(qs)[1] for qs in panels] + [
        tuple(v - t.N for v in f.partitions(panels[0])[3])
    ]
    indices = [(a + t.N * i, b + t.N * i) for i, (a, b) in enumerate(parts)]
    ref = t.trace(z, c.BASE)
    out = {}
    for m in f.MODES:
        raw = t.trace(z, m)
        if not np.array_equal(raw[:, : f.W], ref[:, : f.W]):
            raise ValueError("Mismatch before first branch")
        curve = []
        for k in range(52):
            sl = slice(k * f.W, (k + 1) * f.W)
            curve.append(
                [
                    metrics(ref[a, sl] - ref[b, sl], raw[a, sl] - raw[b, sl])
                    for a, b in indices
                ]
            )
        out[m] = curve
    j.c.save(READY, cfg, out, checked)
    print("Verified profiles", list(out), len(out["fit"]), flush=True)


def job():
    from campaign import Work

    return Work(
        "scale-premise-profile",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--scale-curve"),
        tuple(t.stage().marker(m) for m in MODES),
    )


def report():
    if not READY.is_file():
        return []
    data = checked()
    result = []
    for m in f.MODES:
        for k, values in enumerate(data[m]):
            result.append(
                row(
                    m,
                    k // 2,
                    "after" if k % 2 else "before",
                    *(f"{v:.4f}" for pair in values for v in pair),
                )
            )
    return [
        START
        + " [Diagnostic](ACTIVATIONS.md#can-the-first-two-feed-forward-layers-earn-their-space). Each row measures final-token differences between paired prompts just before or after the specified feed-forward branch. Each task has two columns. Along is the coefficient of the reference difference in the compact one. Size is the length relative to the reference. The original has one in both columns.",
        "",
        *table(
            "File/Layer/Branch/Initial along/Size/Shifted along/Size/Card along/Size",
            result,
            3,
        ),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
