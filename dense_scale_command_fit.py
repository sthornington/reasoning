"""Fit layer-22 residuals at command openings or every token, protecting comparison endings."""

import math
from pathlib import Path

import dense_scale_bridge as b
import dense_scale_command_trace as tr
from binding_portable import checksum
from width_study import read

x, c, j, f = b.x, b.c, b.j, b.x.f
ROOT = tr.ROOT / "write"
SCRIPT = Path(__file__)
READY = ROOT / "files.json"
NULL, OPEN, ALL, WRONG = ARMS = ("zero", "opening", "whole", "exchange")
SPLITS = ("training", "held")
SECTIONS = (*tr.SECTIONS, "all")


def config():
    return {
        "script": checksum(SCRIPT),
        "bridge": checksum(b.SCRIPT),
        "commands": checksum(tr.SCRIPT),
        "rank": b.RANK,
        "penalty": b.RIDGE,
        "source": read(x.marker(x.FIT))["digest"],
        "states": [read(tr.marker(m))["digest"] for m in tr.ORDER],
    }


def files(m):
    if m not in ARMS:
        raise ValueError("Unknown command treatment")
    return b.files(b.NULL)[0], ROOT / (m + ".gguf")


def deployment(m):
    if m in (c.BASE, c.RESET):
        return b.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    ref = b.checked()["refs"][b.NULL]
    if (
        set(doc["refs"]) != set(ARMS)
        or len({u["adapter"] for u in doc["refs"].values()}) != len(ARMS)
        or set(doc["profiles"]) != set(ARMS)
    ):
        raise ValueError("Missing independent files")
    for m in ARMS:
        info = doc["refs"][m]
        if any(ref[k] != info[k] for k in ("bytes", "model", "parameters")) or info[
            "bytes"
        ] != sum(v.stat().st_size for v in files(m)):
            raise ValueError("Physical budget changed")
        if verify:
            x.r.t.a.verify(info, files(m))
        meas = doc["profiles"][m]
        if not 0 <= meas["guard"] < 0.01:
            raise ValueError("Lost training protection")
        for key in SPLITS:
            if set(meas[key]) != set(SECTIONS):
                raise ValueError("Missing prefix class")
            for steps, err, added in meas[key].values():
                if (
                    type(steps) != int
                    or steps < 1
                    or not all(math.isfinite(v) and v >= 0 for v in (err, added))
                    or (m == NULL and (err != 1 or added != 0))
                ):
                    raise ValueError("Invalid projection score")
            if sum(meas[key][k][0] for k in tr.SECTIONS) != meas[key]["all"][0]:
                raise ValueError("Incomplete prefix classes")
    return doc


def states(m):
    import numpy as np

    width = x.width(m)
    z = np.memmap(
        tr.marker(m).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(tr.N + len(tr.DUP), x.stride(m) // 4),
    )[: tr.N]
    h = z[:, 3 * width : 4 * width].astype(float)
    y = z[:, 4 * width : 4 * width + f.W].astype(float)
    if not np.isfinite(h).all() or not np.isfinite(y).all():
        raise ValueError("Invalid captured states")
    return h, y


def solve(raw, start, end, guard, terms, rank=b.RANK):
    import numpy as np

    if not len(raw) == len(start) == len(end) == len(terms) or any(
        v[0] >= 12 for v in terms
    ):
        raise ValueError("Only training commands may enter fit")
    swap = tr.partners(terms)
    first = np.array([q[3] == 0 for q in terms])
    lengths = np.linalg.norm(raw, axis=1, keepdims=True)
    if not first.any() or first.all() or (lengths <= 0).any():
        raise ValueError("Missing training types")
    vectors, sigma, _ = np.linalg.svd(guard.T, full_matrices=False)
    span = vectors[:, sigma > sigma[0] * 1e-12]
    features = raw / lengths
    design = features - (features @ span) @ span.T
    desired = end - start
    basis = np.linalg.svd(desired, full_matrices=False)[2][:rank]
    targets = desired @ basis.T / lengths
    other = (end[swap] - start) @ basis.T / lengths
    opening = b.learn(design[first], design[:0], targets[first])
    both = b.learn(design, design[:0], np.hstack([targets, other]))
    if (
        basis.shape != (rank, start.shape[1])
        or np.max(np.abs(span.T @ np.hstack([opening, both]))) > 1e-6
    ):
        raise ValueError("Incomplete or unprotected fit")
    return basis, {
        NULL: np.zeros_like(opening),
        OPEN: opening,
        ALL: both[:, :rank],
        WRONG: both[:, rank:],
    }


def diagnostic(mats, raw, start, end, guard, terms):
    import numpy as np

    left = mats[b.A][4:].astype(float).T
    right = mats[b.B][:, 4:].astype(float).T * (b.a.ALPHA / (4 + b.RANK))
    delta = (raw @ left) @ right
    target = end - start
    scale = float(np.mean(np.sum(target[: tr.TRAIN] ** 2, axis=1)))
    if not scale > 0:
        raise ValueError("No donor contrast")
    profile = {
        "guard": float(np.mean(np.sum(((guard @ left) @ right) ** 2, axis=1)) / scale)
    }
    for part in SPLITS:
        out = profile[part] = {}
        for k in SECTIONS:
            sel = np.array(
                [
                    (key[0] < 12) == (part == SPLITS[0]) and k in ("all", key[4])
                    for key in terms
                ]
            )
            a = target[sel]
            y = delta[sel]
            total = float(np.sum(a * a))
            if total <= 0:
                raise ValueError("Empty section")
            out[k] = [
                len(a),
                float(np.sum((a - y) ** 2) / total),
                float(np.sum(y * y) / total),
            ]
    return profile


def run():
    import bit_tensors

    if READY.is_file():
        return checked(verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    x.checked(x.FIT, verify=True)
    guard = b.samples(x.FIT)[0][: x.r.N, -1].astype(float)
    for m in tr.ORDER:
        tr.checked(m, verify_file=True)
    raw, start = states(x.FIT)
    _, end = states(x.PARENT)
    terms = tr.manifest()[0]
    n = tr.TRAIN
    basis, updates = solve(raw[:n], start[:n], end[:n], guard, terms[:n])
    gg = bit_tensors.library()
    _, ref, paths = x.deployment(x.FIT)
    x.r.t.a.verify(ref, paths)
    old = {q.name: q.data for q in gg.GGUFReader(str(paths[1])).tensors}
    refs, profiles = {}, {}
    for m in ARMS:
        tensors = b.expand(old, updates[m], basis)
        dest = files(m)[1]
        b.a.write(gg, dest, tensors)
        saved = {z.name: z.data for z in gg.GGUFReader(str(dest)).tensors}
        if (
            sum(v.size for v in saved.values()) - sum(v.size for v in old.values())
            != b.EXTRA
        ):
            raise ValueError("Wrong number of factors")
        profiles[m] = diagnostic(saved, raw, start, end, guard, terms)
        refs[m] = {
            **ref,
            "adapter": checksum(dest),
            "parameters": ref["parameters"] + b.EXTRA,
            "bytes": sum(k.stat().st_size for k in files(m)),
        }
        print(
            "Audited command correction",
            m,
            profiles[m]["guard"],
            profiles[m]["held"]["all"],
            flush=True,
        )
    x.r.t.a.verify(ref, paths)
    j.c.save(
        READY,
        cfg,
        {"refs": refs, "profiles": profiles},
        lambda file: checked(file, True),
    )


def job():
    from campaign import Work

    return Work(
        "command-fit",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--command-fit"),
        (b.READY, *(tr.marker(m) for m in tr.ORDER)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
