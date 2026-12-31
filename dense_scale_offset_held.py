"""Reconstruct two-channel activity on reserved questions and evidence states."""

import math
from pathlib import Path

import dense_scale_offset_fit as h
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from width_study import read

d, g, c = h.d, h.g, h.c
u = d.t
ROOT = h.ROOT
SCRIPT = Path(__file__)
READY = ROOT / "held.json"
START = "**Does suppressing the gates transfer to new evidence histories?**"
MODES = ("origin", *h.TREATMENTS)


def config():
    return {
        "program": checksum(SCRIPT),
        "implementation": checksum(h.SCRIPT),
        "states": read(u.READY)["digest"],
        "reference": [
            read(u.stage().marker(m))["digest"] for m in (c.BASE, d.x.FIT, c.RESET)
        ],
        "offsets": read(h.READY)["digest"],
    }


def checked(file=READY):
    doc = h.j.c.load(file, config())
    if set(doc) != set(g.WIDTHS):
        raise ValueError("Missing width")
    for results in doc.values():
        if set(results) != set(MODES):
            raise ValueError("Missing control")
        for arm, panels in results.items():
            if set(panels) != set(u.PANELS):
                raise ValueError("Missing domain")
            for med, high, diff, tiny, off in panels.values():
                if (
                    not all(math.isfinite(a) and a >= 0 for a in (med, high, diff))
                    or high < med
                    or arm == "origin"
                    and diff != 0
                    or any(type(i) != int or not 0 <= i <= u.N for i in (tiny, off))
                ):
                    raise ValueError("Unverified signal")
    return doc


def channel(z, base, scale, pair, mats):
    import numpy as np

    x = z * scale
    gate, up = [
        x
        @ (
            original
            + mats[name + d.HI][pair].astype(float) @ mats[name + d.LO].astype(float)
        ).T
        for original, name in zip(base[:2], (d.a.GATE, d.a.UP), strict=True)
    ]
    down = (
        base[2]
        + mats[d.a.DOWN + d.HI][:, 4:6].astype(float)
        @ mats[d.a.DOWN + d.LO][4:6, pair].astype(float)
        / 4
    )
    return (gate / (1 + np.exp(-np.clip(gate, -100, 100))) * up) @ down.T, gate.max(
        axis=1
    )


def summarize(reference, vectors, peak, level):
    import numpy as np

    if (
        reference.shape != vectors.shape
        or peak.shape != (len(reference),)
        or not level > 0
    ):
        raise ValueError("Mismatched gate measurements")
    mag = np.linalg.norm(vectors, axis=1) / level
    delta = np.linalg.norm(vectors - reference, axis=1) / level
    return [
        float(np.median(mag)),
        float(np.percentile(mag, 90)),
        float(np.median(delta)),
        int((mag < 0.1).sum()),
        int((peak < -11).sum()),
    ]


def run():
    import numpy as np

    import bit_tensors

    if READY.is_file():
        return checked()
    cfg = config()
    gg = bit_tensors.library()
    h.checked(verify=True)
    pair = d.a.checked()["pair"]
    cap = u.stage()
    cap.checked(c.RESET, verify=True)
    out = {}
    for size, m in ((g.SMALL, d.x.FIT), (g.WIDE, c.BASE)):
        cap.checked(m, verify=True)
        _, info, plain = g.source(size)
        u.r.t.a.verify(info, plain)
        _, base, scale, _, _ = d.material(gg, plain, pair)
        _, old, source = h.baseline(size)
        u.r.t.a.verify(old, source)
        original = h.weights(gg, source)
        train = h.calibration(size)[: g.N]
        level = float(
            np.median(
                np.linalg.norm(channel(train, base, scale, pair, original)[0], axis=1)
            )
        )
        data = d.l.normalize(g.after.impact.states(cap, m, d.K))
        reference = channel(data, base, scale, pair, original)[0]
        out[size] = {}
        for tag in MODES:
            params = (
                original
                if tag == "origin"
                else h.weights(gg, h.files(size + "-" + tag))
            )
            vectors, gate = channel(data, base, scale, pair, params)
            stats = {}
            for i, name in enumerate(u.PANELS):
                idx = slice(u.N * i, u.N * (i + 1))
                stats[name] = summarize(reference[idx], vectors[idx], gate[idx], level)
            out[size][tag] = stats
            print("Verified held response", size, tag, stats["history"], flush=True)
    h.j.c.save(READY, cfg, out, checked)


def job():
    from campaign import Work

    return Work(
        "offset-held",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--offset-held"),
        (h.READY, u.READY),
    )


def report():
    if not READY.is_file():
        return []
    measurements = checked()
    rows = []
    for size in g.WIDTHS:
        for name in u.PANELS:
            for tag in MODES:
                stats = measurements[size][tag][name]
                rows.append(
                    row(size, name, tag, *(f"{v:.5f}" for v in stats[:3]), *stats[3:])
                )
    return [
        START
        + " [Held inputs](ACTIVATIONS.md#will-the-gate-stay-quiet-on-new-evidence-states). Each row uses 384 identical branch inputs. Median and P90 describe output magnitude relative to the original training median at that size. Change is the median norm of the difference from Origin in those units. Tiny counts magnitudes below 0.1. Off requires both gate inputs below −11. These are local estimates before propagation.",
        "",
        *table("Width/Panel/Offset/Median/P90/Change/Tiny/Off", rows, 3),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
