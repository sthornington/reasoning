"""Screen fits of the variation between rule switches, reserving two full panels."""

import math
import os
import sys

import rule_restore_check as c
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

pair = c.pair
fit = c.fit
PANELS = tuple(c.SIZES)[1:]
METHODS = ("phase", "both", "center12", "rotate12", "center68", "rotate68")


def marker(k):
    return c.root(k) / "centered.json"


def job(k):
    from campaign import Work

    return Work(
        "rule-restore-center-" + k,
        marker(k),
        ("./torch-run", "rule_restore_center.py", k),
        (c.marker(k, True),),
    )


def design(groups, energy):
    import numpy as np

    if not groups or not 0 < energy < math.inf:
        raise ValueError("Empty objective")
    xs, ys, controls = [], [], []
    for x, y in groups:
        if len(x) != len(y) or len(y) < 2:
            raise ValueError("Need independent pairs")
        xs.append(x - x.mean(0))
        ys.append(y - y.mean(0))
        controls.append(np.roll(ys[-1], len(y) // 2, axis=0))
    target = np.vstack(ys)
    norm = np.sum(target**2)
    if not 0 < norm < math.inf:
        raise ValueError("No variation")
    return (
        np.vstack(xs),
        target,
        np.vstack(controls),
        np.full(len(target), energy / norm),
    )


def ceiling(y, rank):
    import numpy as np

    z = y - y.mean(0)
    values = np.maximum(0, np.linalg.eigvalsh(z @ z.T))
    if not 0 < rank < len(values) or not values.sum() > 0:
        raise ValueError("Invalid oracle span")
    return float(np.sqrt(values[:-rank].sum() / values.sum()))


def config(k):
    return {
        "version": 1,
        "reference": digest(read(c.marker(k, True))),
        "panels": list(PANELS),
        "rank": fit.RANK,
        "methods": list(METHODS),
    }


def checked(k):
    doc = read(marker(k))
    data = doc["data"]
    baseline = c.checked(k)
    if (
        config(k) != doc["config"]
        or digest(data) != doc["digest"]
        or set(data) != set(PANELS)
    ):
        raise ValueError("Changed screen")
    for p, rows in data.items():
        if set(rows) != {"oracle", *METHODS} or not 0 <= rows["oracle"] <= 1:
            raise ValueError("Changed limits")
        for name in METHODS:
            raw, error, lower = rows[name]
            if (
                not 0 <= raw < math.inf
                or not 0 <= error < math.inf
                or not rows["oracle"] - 1e-7 <= lower <= min(1.000001, error + 1e-7)
            ):
                raise ValueError("Invalid error floor")
            if name in ("phase", "both") and any(
                abs(a - b) > 1e-7
                for a, b in zip((raw, error), baseline[name][p][:2], strict=True)
            ):
                raise ValueError("Replication did not replay")
    return data


def selected(data):
    return all(
        data[q]["center68"][1] + 0.05
        <= min(data[q][m][1] for m in ("both", "rotate68"))
        and data[q]["center68"][0] <= data[q]["both"][0] + 0.01
        for q in PANELS[:2]
    )


def compute(k):
    os.environ["OPENBLAS_NUM_THREADS"] = "3"
    import numpy as np

    cfg = config(k)
    c.checked(k)
    pair.checked(k + "-both")
    c.trace.checked(k, True)
    file = c.root(k) / "donor.bin"
    if checksum(file) != read(c.marker(k))["files"]["donor"]:
        raise ValueError("Changed donor")
    sample = np.fromfile(file, dtype="<f4").reshape(c.COUNT, 2, c.trace.STRIDE)
    col = c.trace.WIDTH
    x = sample[:, 0, :col].astype(float)
    y = sample[:, 1, col:].astype(float) - sample[:, 0, col:]
    dx = x[1::2] - x[::2]
    dy = y[1::2] - y[::2]
    x, y, w, groups, _, _ = c.parts.inputs(k)
    idx = [i for i, v in enumerate(groups) if v == ("logic", "opening")]
    xa, ya, wa, penalty = pair.augment(x[: len(w)], y[: len(w)], w, idx)
    ordinary = (xa[len(w) :], ya[len(w) :])
    energy = float(np.sum(wa[len(w) :, None] * ordinary[1] ** 2))
    train = c.SIZES["Confirmation"]
    groups = [ordinary, (dx[:train], dy[:train])]
    if (len(ordinary[0]), train) != (12, 56):
        raise ValueError("Changed training groups")
    gg = fit.chain.base.bit_tensors.library()
    models = {
        name: c.parts.factors(gg, study.path(k + "-" + name))
        for name, study in (("phase", fit), ("both", pair))
    }
    for count, rows in ((12, groups[:1]), (68, groups)):
        xx, yy, rr, ww = design(rows, energy)
        for name, response in (("center", yy), ("rotate", rr)):
            a, b, _ = fit.regress(
                np.vstack([xa, xx]),
                np.vstack([ya, response]),
                np.r_[wa, ww],
                penalty=penalty,
            )
            models[name + str(count)] = (a, b)
    data = {}
    offset = train
    for panel in PANELS:
        end = offset + c.SIZES[panel]
        xx, yy = dx[offset:end], dy[offset:end]
        values = {"oracle": ceiling(yy, fit.RANK)}
        for name, (a, b) in models.items():
            pred = (xx @ a) @ b.T
            values[name] = [
                *c.contrast(yy, pred)[:2],
                pair.lower_bound(yy - yy.mean(0), b),
            ]
        data[panel] = values
        offset = end
    if offset != len(dy) or cfg != config(k):
        raise ValueError("Different panels")
    return models, data, dx[train:], dy[train:]


def run(k):
    cfg = config(k)
    _, data, _, _ = compute(k)
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified", k, selected(checked(k)), flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key)
