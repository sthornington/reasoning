"""Resolve a rank-constrained repair into average and within-group supervision."""

import math
import os
import sys
from collections import defaultdict

import rule_restore_fit as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

trace = fit.trace
MODES = ("shared", "detail", "reverse")
ALL = (*fit.MODES, *MODES)
LIVE = ("open2", "span2")
ARMS = {k + "-" + m: (k, m) for k in trace.BASES for m in MODES}
RESTORED = {k + "-reset": k for k in LIVE}
SUMMARY = ("average", "centered", "pairs", "gain", "orthogonal")


def base(key):
    return RESTORED[key] if key in RESTORED else ARMS[key][0]


def root(k):
    return trace.root(k) / "parts"


def path(key):
    if key not in ARMS:
        raise ValueError("Invalid part")
    return root(base(key)) / (key + ".gguf")


def marker(k):
    return root(k) / "fits.json"


def job(k):
    from campaign import Work

    return Work(
        "rule-restore-parts-" + k,
        marker(k),
        ("./torch-run", "rule_restore_parts.py", k),
        (fit.marker(k),),
    )


def config(k):
    cfg = fit.config(k)
    return {
        "version": 1,
        "source": digest(read(fit.marker(k))),
        "layer": cfg["layer"],
        "ridge": cfg["ridge"],
        "rank": cfg["rank"],
        "modes": list(MODES),
    }


def averages(y, groups, w):
    import numpy as np

    if (
        len(y) != len(groups)
        or w.shape != (len(y),)
        or not np.isfinite(w).all()
        or not (w > 0).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Bad group input")
    buckets = defaultdict(list)
    for i, k in enumerate(groups):
        buckets[k].append(i)
    target = np.empty_like(y, dtype=float)
    for ids in buckets.values():
        target[ids] = np.average(y[ids], axis=0, weights=w[ids])
    return target


def resolve(x, y, b, w, groups):
    """Solve both contributions together, conditional on a fixed output subspace."""
    import numpy as np

    if len(x) != len(y) or b.shape[0] != y.shape[1] or not np.isfinite(x).all():
        raise ValueError("Mismatched projection")
    scaled = np.sqrt(w)[:, None]
    z = scaled * x
    gram = z @ z.T
    penalty = fit.RIDGE * np.trace(gram) / len(z)
    if not 0 < penalty < math.inf:
        raise ValueError("Invalid penalty")
    # Loaded B includes column scaling and rounding to half precision.
    coordinates = np.linalg.solve(b.T @ b, (y @ b).T).T
    shared = averages(coordinates, groups, w)
    rhs = np.hstack((shared, coordinates - shared))
    gram.flat[:: len(z) + 1] += penalty
    return np.hsplit(z.T @ np.linalg.solve(gram, scaled * rhs), 2)


def rule_pairs(rows):
    for split in ("fit", "select", "check"):
        seqs = [r[2] for r in rows if r[0] == "logic" and r[1] == split]
        if len(seqs) != (24 if split == "fit" else 12) or any(
            len(a) != len(b) or sum(x != y for x, y in zip(a, b, strict=True)) != 2
            for a, b in zip(seqs[::2], seqs[1::2], strict=True)
        ):
            raise ValueError("Changed rule pairs")


def profile(target, pred, labels):
    import numpy as np

    if pred.shape != target.shape or len(labels) != len(target):
        raise ValueError("Mismatched openings")
    w = np.ones(len(labels))
    means = averages(target, labels, w)
    found = averages(pred, labels, w)
    rule = [i for i, k in enumerate(labels) if k == "logic"]
    if not rule or len(rule) % 2:
        raise ValueError("Incomplete rule")

    def contrast(v):
        return v[rule[1::2]] - v[rule[::2]]

    def error(y, p):
        if np.linalg.norm(y) == 0:
            raise ValueError("Undefined contrast")
        return float(np.linalg.norm(y - p) / np.linalg.norm(y))

    y, p = contrast(target), contrast(pred)
    pair_error = error(y, p)
    gain = float(np.vdot(y, p) / np.vdot(y, y))
    orthogonal = error(y, y + p - gain * y)
    if not np.isclose(pair_error**2, (gain - 1) ** 2 + orthogonal**2):
        raise ValueError("Bad contrast geometry")
    return dict(
        zip(
            SUMMARY,
            (
                error(means, found),
                error(target - means, pred - found),
                pair_error,
                gain,
                orthogonal,
            ),
            strict=True,
        )
    )


def factors(gg, file):
    import numpy as np

    book = gg.GGUFReader(str(file))
    if float(book.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != fit.RANK:
        raise ValueError("Unexpected adapter scale")
    a, b = book.tensors
    if not a.name.endswith(".lora_a") or b.name != a.name[:-1] + "b":
        raise ValueError("Unexpected down factors")
    return np.array(a.data, dtype=float).T, np.array(b.data, dtype=float)


def checked(key):
    k = base(key)
    doc = read(marker(k))
    data = doc["data"]
    files = data["files"]
    originals = fit.checked(k + "-phase")
    if (
        doc["config"] != config(k)
        or digest(data) != doc["digest"]
        or set(files) != {k + "-" + m for m in MODES}
        or set(data["profiles"]) != set(ALL)
        or len({v["sha256"] for v in (*files.values(), *originals.values())})
        != len(ALL)
        or any(not 0 <= data[q] < 0.003 for q in ("error", "reverse_error"))
    ):
        raise ValueError("Altered decomposition")
    for name, rec in files.items():
        if (
            rec["bytes"] != originals[k + "-phase"]["bytes"]
            or rec["parameters"] != trace.STRIDE * fit.RANK
            or path(name).stat().st_size != rec["bytes"]
            or checksum(path(name)) != rec["sha256"]
        ):
            raise ValueError("Altered intervention")
    check_profiles(data["profiles"])
    return files


def check_profiles(profiles):
    for v in profiles.values():
        if (
            set(v) != set(SUMMARY)
            or not all(
                math.isfinite(a) and (p == "gain" or a >= 0) for p, a in v.items()
            )
            or not math.isclose(
                v["pairs"] ** 2,
                (v["gain"] - 1) ** 2 + v["orthogonal"] ** 2,
                abs_tol=1e-10,
            )
        ):
            raise ValueError("Altered contrast")


def inputs(k):
    import numpy as np

    rows = trace.material()
    rule_pairs(rows)
    positions = trace.positions(rows)
    w, _ = fit.design(positions)
    n = len(w)
    groups = [(task, stage) for _, task, _, stage, _ in positions[:n]]
    opening = [
        i
        for i, (_, _, split, phase, _) in enumerate(positions)
        if split != "fit" and phase == "opening"
    ]
    if n != 1023 or len(set(groups)) != 7 or len(opening) != 44:
        raise ValueError("Wrong supervision")
    labels = [positions[i][1] for i in opening]

    def load(name):
        return fit.chain.arrays(
            np.memmap(trace.root(k) / (name + ".bin"), mode="r", dtype="<f4"),
            [len(r[3]) for r in rows],
        )

    x, before = load("before")
    _, after = load("after")
    x = x.astype(float)
    y = after.astype(float) - before
    return x, y, w, groups, opening, labels


def run(k):
    os.environ["OPENBLAS_NUM_THREADS"] = "3"
    os.environ["OMP_NUM_THREADS"] = "3"
    import numpy as np
    import torch

    import down_lora

    cfg = config(k)
    fit.checked(k + "-phase")
    trace.checked(k, True)
    root(k).mkdir(parents=True, exist_ok=True)
    x, y, w, groups, opening, labels = inputs(k)
    n = len(w)
    gg = fit.chain.base.bit_tensors.library()
    outputs = {}
    files = {}
    for mode in fit.MODES:
        a, b = factors(gg, fit.path(k + "-" + mode))
        outputs[mode] = (x @ a) @ b.T
    _, b = factors(gg, fit.path(k + "-phase"))
    shared, detail = resolve(x[:n], y[:n], b, w, groups)
    for mode, a in zip(MODES, (shared, detail, shared - detail), strict=True):
        key = k + "-" + mode
        pair = (torch.from_numpy(a.T.copy()).half(), torch.from_numpy(b).half())
        down_lora.export(gg, path(key), [pair], layers=[cfg["layer"]], alpha=fit.RANK)
        aa, bb = factors(gg, path(key))
        if not np.array_equal(bb, b):
            raise ValueError("Changed output basis")
        outputs[mode] = (x @ aa) @ bb.T
        files[key] = {
            "bytes": path(key).stat().st_size,
            "sha256": checksum(path(key)),
            "parameters": aa.size + bb.size,
        }

    def mismatch(target, other):
        return float(np.linalg.norm(target - other) / np.linalg.norm(target))

    data = {
        "files": files,
        "error": mismatch(outputs["phase"], outputs["shared"] + outputs["detail"]),
        "reverse_error": mismatch(
            outputs["reverse"], outputs["shared"] - outputs["detail"]
        ),
        "profiles": {
            m: profile(y[opening], p[opening], labels) for m, p in outputs.items()
        },
    }
    if cfg != config(k) or any(
        not 0 <= data[q] < 0.003 for q in ("error", "reverse_error")
    ):
        raise ValueError("Failed reconstruction")
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    checked(k + "-shared")
    print(
        "Verified",
        k,
        round(data["error"], 6),
        round(data["reverse_error"], 6),
        flush=True,
    )


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key)
