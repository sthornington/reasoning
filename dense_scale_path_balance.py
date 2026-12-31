"""Separate paired response averages and differences before fitting each low-rank map."""

import math
from pathlib import Path

import dense_scale_path_fit as previous
from binding_portable import checksum
from width_study import read

tr, x, j, c, b = previous.tr, previous.x, previous.j, previous.c, previous.b
SCRIPT = Path(__file__)
ROOT = tr.ROOT / "split"
AUDIT = ROOT / "spread.json"
NULL, MEAN, PAIR, NEG = ARMS = ("zero", "average", "paired", "negative")
WIDTHS = (18, 9)
d = j.d.previous.isolate(previous)
d.SCRIPT = SCRIPT
d.ROOT = ROOT
d.READY = ROOT / "files.json"
d.NULL = NULL
d.ARMS = ARMS
d.MATCH = PAIR
_verify_files = d.checked


def verify_files(file=None, verify=False):
    # The isolated module's original default argument captured the older file path.
    return _verify_files(file or d.READY, verify=verify)


d.checked = verify_files


def config():
    return {
        **previous.config(),
        "split": checksum(SCRIPT),
        "reference": read(previous.READY)["digest"],
        "widths": list(WIDTHS),
    }


def remove(rows, other):
    import numpy as np

    vectors, sigma, _ = np.linalg.svd(other.T, full_matrices=False)
    span = vectors[:, sigma > sigma[0] * 1e-12]
    return rows - (rows @ span) @ span.T


def relative(inputs, targets, rank):
    import numpy as np

    lengths = np.linalg.norm(targets, axis=1, keepdims=True)
    if not np.all(lengths > 0):
        raise ValueError("Undefined relative target")
    x, y = inputs / lengths, targets / lengths
    typical = np.median(np.linalg.norm(x, axis=1))
    if not typical > 0:
        raise ValueError("No projected input")
    basis = np.linalg.svd(y, full_matrices=False)[2][:rank]
    p = b.learn(x / typical, x[:0], y @ basis.T) / typical
    if len(basis) != rank or not np.isfinite(p).all():
        raise ValueError("Short rank or invalid fit")
    return p, basis


def solve(raw, start, end, depths, guard, reader, write, widths=WIDTHS):
    import numpy as np

    if (
        not len(raw) == len(start) == len(end) == len(depths)
        or len(raw) % 2
        or not np.array_equal(depths[::2], depths[1::2])
        or set(depths) != set(tr.LENGTHS[1:])
    ):
        raise ValueError("Incomplete training pairs")

    def parts(a):
        return (a[::2] + a[1::2]) / 2, (a[::2] - a[1::2]) / 2

    avg, diff = parts(remove(raw, guard))
    common, signal = parts(end - start - np.outer(raw @ reader, write))
    u, left = relative(remove(avg, diff), common, widths[0])
    v, right = relative(remove(diff, avg), signal, widths[1])
    if (
        max(
            np.max(abs(diff @ u)),
            np.max(abs(avg @ v)),
            np.max(abs(guard @ np.hstack([u, v]))),
        )
        > 1e-5
    ):
        raise ValueError("Crossed training subspaces")
    full = np.column_stack([reader, u, v])
    return np.vstack([write, left, right]), {
        NULL: np.zeros_like(full),
        MEAN: np.column_stack([reader, u, np.zeros_like(v)]),
        PAIR: full,
        NEG: np.column_stack([reader, u, -v]),
    }


d.config = config
d.solve = solve


def groups():
    qs = tr.s.study()[tr.s.TRAIN]
    lut = {
        tuple(v[:-3]): q.group
        for q, v in zip(qs, x.r.origin.inputs()[tr.s.TRAIN], strict=True)
    }
    keys = [(lut[tuple(a)], lut[tuple(b)]) for a, b in tr.panel()]
    half = tr.e.N // 2
    names = [a for a, _ in keys[half:]]
    if (
        any(a != b for a, b in keys)
        or len(set(names)) != 12
        or {a for a, _ in keys[:half]} & set(names)
        or any(len(set(names[k : k + 6])) != 1 for k in range(0, half, 6))
    ):
        raise ValueError("Wrong group alignment")
    return len(set(names))


def spread(target, delta):
    import numpy as np

    if len(target) != 144 or target.shape != delta.shape:
        raise ValueError("Expected twelve complete groups")

    def paired(values):
        q = values[::2] - values[1::2]
        return np.sum(q * q, axis=1).reshape(12, 6).sum(axis=1)

    ref = paired(target)
    err = paired(target - delta)
    if not (ref > 0).all():
        raise ValueError("Zero group denominator")
    keep = np.argsort(ref, kind="stable")[:-2]
    return [
        float(err.sum() / ref.sum()),
        int(np.sum(err < ref)),
        float(np.median(err / ref)),
        float(1 - ref[keep].sum() / ref.sum()),
        float(err[keep].sum() / ref[keep].sum()),
    ]


def sources():
    return [
        (prev, m)
        for prev in (previous, d)
        for m in prev.ARMS
        if m != prev.NULL or prev == d
    ]


def stamp():
    return {
        "analysis": checksum(SCRIPT),
        "groups": groups(),
        "sources": [read(s.READY)["digest"] for s in (previous, d)],
    }


def checked(file=AUDIT, verify=False):
    results = j.c.load(file, stamp())
    if set(results) != {m for _, m in sources()}:
        raise ValueError("Missing files")
    for driver in (previous, d):
        doc = driver.checked(verify=verify)
        for m in driver.ARMS:
            if driver == previous and m == previous.NULL:
                continue
            for k, (pooled, win, med, share, trim) in enumerate(results[m]):
                if (
                    not all(
                        math.isfinite(q) and q >= 0 for q in (pooled, med, share, trim)
                    )
                    or type(win) != int
                    or not 0 <= win <= 12
                    or not 0 < share < 1
                    or share != results[NULL][k][3]
                    or abs(pooled - doc["effects"][m]["held"][k][2]) > 1e-7
                    or (m == NULL and (pooled != 1 or med != 1 or trim != 1 or win))
                ):
                    raise ValueError("Changed group score")
            if len(results[m]) != len(tr.LENGTHS):
                raise ValueError("Missing prefix")
    return results


def run():
    import numpy as np

    import bit_tensors

    if AUDIT.exists():
        return checked(verify=True)
    d.run()
    cfg = stamp()
    keys = tr.terms(tr.checked(verify=True)["sizes"])
    raw, start = previous.states(x.FIT, len(keys))
    _, end = previous.states(x.PARENT, len(keys))
    indices = np.array([k if g >= tr.e.N // 2 else -1 for g, k, _ in keys])
    gg = bit_tensors.library()
    result = {}
    for driver, m in sources():
        saved = {z.name: z.data for z in gg.GGUFReader(str(driver.files(m)[1])).tensors}
        left = saved[b.A][4:].astype(float).T * (b.a.ALPHA / (4 + b.RANK))
        right = saved[b.B][:, 4:].astype(float).T
        delta = (raw @ left) @ right
        result[m] = [
            spread((end - start)[indices == k], delta[indices == k]) for k in tr.LENGTHS
        ]
        print("Verified group counts", m, *[v[1] for v in result[m]], flush=True)
    j.c.save(AUDIT, cfg, result, lambda p: checked(p, True))


def job():
    from campaign import Work

    return Work(
        "path-balance",
        AUDIT,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--path-balance"),
        (previous.READY, tr.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
