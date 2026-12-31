"""Hold the original opening edit fixed while fitting the subsequent work states."""

import math
from pathlib import Path

import dense_scale_bridge as b
import dense_scale_path_trace as tr
from binding_portable import checksum
from width_study import read

x, c, j, f = tr.x, tr.c, tr.j, tr.x.f
entry = tr.n.d
ROOT = tr.ROOT / "write"
READY = ROOT / "files.json"
SCRIPT = Path(__file__)
NULL, OPEN, COMMON, MATCH, SWAP = ARMS = ("zero", "start", "common", "matched", "swap")
SPLITS = ("train", "held")


def files(m):
    if m not in ARMS:
        raise ValueError("Unknown trajectory edit")
    return b.files(b.NULL)[0], ROOT / (m + ".gguf")


def deployment(m):
    if m in (c.BASE, c.RESET):
        return b.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def config():
    return {
        "fit": checksum(SCRIPT),
        "capture": checksum(tr.SCRIPT),
        "bridge": checksum(b.SCRIPT),
        "states": read(tr.READY)["digest"],
        "entry": read(entry.READY)["digest"],
        "rank": b.RANK,
        "penalty": b.RIDGE,
    }


def states(m, count):
    import numpy as np

    a = np.memmap(
        tr.dest(m), dtype="<f4", mode="r", shape=(count, x.width(m) + f.W)
    ).astype(float)
    if not np.isfinite(a).all():
        raise ValueError("Bad activation")
    return a[:, : x.width(m)], a[:, x.width(m) :]


def solve(raw, start, end, depths, guard, reader, write, rank=b.RANK):
    import numpy as np

    n = len(raw)
    lens = np.linalg.norm(raw, axis=1, keepdims=True)
    if (
        not n
        or n % 2
        or not n == len(start) == len(end) == len(depths)
        or not np.array_equal(depths[::2], depths[1::2])
        or set(depths) != set(tr.LENGTHS[1:])
        or (lens <= 0).any()
    ):
        raise ValueError("Need complete later steps on each training pair")
    u, s, _ = np.linalg.svd(guard.T, full_matrices=False)
    span = u[:, s > s[0] * 1e-12]
    inputs = raw / lens
    inputs -= (inputs @ span) @ span.T
    expected = start + np.outer(raw @ reader, write)
    target = end - expected
    basis = np.linalg.svd(target, full_matrices=False)[2][: rank - 1]
    common = np.empty_like(target)
    for d in tr.LENGTHS[1:]:
        common[depths == d] = target[depths == d].mean(axis=0)
    swap = end[np.arange(n) ^ 1] - expected
    y = np.hstack([v @ basis.T for v in (common, target, swap)]) / lens
    a = b.learn(inputs, inputs[:0], y)
    if basis.shape != (rank - 1, start.shape[1]) or np.max(np.abs(span.T @ a)) > 1e-6:
        raise ValueError("Changed protected reader")
    zero = np.zeros((len(reader), rank))
    projections = {NULL: zero, OPEN: np.column_stack([reader, zero[:, 1:]])}
    for m, p in zip((COMMON, MATCH, SWAP), np.hsplit(a, 3), strict=True):
        projections[m] = np.column_stack([reader, p])
    return np.vstack([write, basis]), projections


def error(target, update):
    import numpy as np

    def ratio(a, y):
        total = float(np.sum(a * a))
        if not total > 0:
            raise ValueError("Missing contrast")
        return float(np.sum((a - y) ** 2) / total)

    def diff(z):
        return z[::2] - z[1::2]

    if len(target) % 2 or len(update) != len(target):
        raise ValueError("Unpaired contrast")
    return [len(target), ratio(target, update), ratio(diff(target), diff(update))]


def diagnostic(saved, raw, start, end, guard, train, depths):
    import numpy as np

    l = saved[b.A][4:].astype(float).T * (b.a.ALPHA / (4 + b.RANK))
    r = saved[b.B][:, 4:].astype(float).T
    added = (raw @ l) @ r
    scale = np.mean(np.sum((end[train] - start[train]) ** 2, axis=1))
    extra = (guard @ l[:, 1:]) @ r[1:]
    result = {"leak": float(np.mean(np.sum(extra**2, axis=1)) / scale)}
    for name, part in zip(SPLITS, (train, ~train), strict=True):
        rows = []
        for k in tr.LENGTHS:
            mask = part & (depths == k)
            rows.append(error(end[mask] - start[mask], added[mask]))
        result[name] = rows
    return result


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    old = b.checked()["refs"][b.NULL]
    refs = doc["refs"]
    if (
        set(refs) != set(ARMS)
        or len({r["adapter"] for r in refs.values()}) != len(ARMS)
        or set(doc["effects"]) != set(ARMS)
    ):
        raise ValueError("Missing independent deployment")
    for m, ref in refs.items():
        if (
            any(ref[k] != old[k] for k in ("bytes", "parameters", "model"))
            or sum(p.stat().st_size for p in files(m)) != ref["bytes"]
        ):
            raise ValueError("Deployment size changed")
        if verify:
            x.r.t.a.verify(ref, files(m))
        info = doc["effects"][m]
        if not 0 <= info["leak"] < 0.001:
            raise ValueError("Unprotected earlier state")
        for split in SPLITS:
            counts = doc["effects"][NULL][split]
            for k, (n, err, contrast) in enumerate(info[split]):
                if (
                    type(n) != int
                    or not 0 < n <= tr.e.N
                    or n % 2
                    or n != counts[k][0]
                    or not all(math.isfinite(z) and z >= 0 for z in (err, contrast))
                    or m == NULL
                    and (err != 1 or contrast != 1)
                ):
                    raise ValueError("Broken layer score")
            if len(info[split]) != len(tr.LENGTHS) or info[split][0][0] != tr.e.N:
                raise ValueError("Missing layer score")
    return doc


def run():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    rows = tr.terms(tr.checked(verify=True)["sizes"])
    entry.checked(verify=True)
    tr.e.checked(x.FIT, verify=True)
    if entry.config()["layer"] != x.K:
        raise ValueError("Different selected site")
    guard = entry.samples(tr.e.SITES.index(x.K)).reshape(-1, x.width(x.FIT))
    raw, start = states(x.FIT, len(rows))
    _, end = states(x.PARENT, len(rows))
    train = np.array([k < tr.e.N // 2 for k, _, _ in rows])
    depths = np.array([d for _, d, _ in rows])
    mask = train & (depths > 0)
    _, ref, paths = x.deployment(x.FIT)
    x.r.t.a.verify(ref, paths)
    gg = bit_tensors.library()

    def load(path):
        obj = gg.GGUFReader(str(path))
        if obj.fields["adapter.lora.alpha"].contents() != b.a.ALPHA:
            raise ValueError("Changed scale")
        return {q.name: q.data for q in obj.tensors}

    old = load(paths[1])
    opening = load(entry.files(entry.MEAN)[1])
    reader = opening[b.A][4].astype(float) / 4
    write = opening[b.B][:, 4].astype(float)
    basis, updates = solve(
        raw[mask], start[mask], end[mask], depths[mask], guard, reader, write
    )
    refs, effects = {}, {}
    for m in ARMS:
        dest = files(m)[1]
        b.a.write(gg, dest, b.expand(old, updates[m], basis))
        saved = load(dest)
        if (
            sum(q.size for q in saved.values()) - sum(q.size for q in old.values())
            != b.EXTRA
            or not np.array_equal(saved[b.B][:, 4], write)
            or (
                m != NULL
                and not np.array_equal(saved[b.A][4].astype(float) / 16, reader)
            )
        ):
            raise ValueError("Unmatched opening term or cost")
        effects[m] = diagnostic(saved, raw, start, end, guard, train, depths)
        refs[m] = {
            **ref,
            "parameters": ref["parameters"] + b.EXTRA,
            "adapter": checksum(dest),
            "bytes": sum(p.stat().st_size for p in files(m)),
        }
        print("Verified later-state edit", m, effects[m]["held"][1], flush=True)
    x.r.t.a.verify(ref, paths)
    j.c.save(READY, cfg, {"effects": effects, "refs": refs}, lambda p: checked(p, True))


def job():
    from campaign import Work

    return Work(
        "path-fit",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--path-fit"),
        (b.READY, tr.READY, entry.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
