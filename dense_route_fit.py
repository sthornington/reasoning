"""Recalibrate the 16 original search projections without storing any repair slots."""

import math
import os
from pathlib import Path

import dense_survivor_fit as s
from binding_portable import checksum

f, c, n, p, v, cap = s.f, s.c, s.n, s.p, s.v, s.cap
LAYOUTS = cap.LAYOUTS
SITES = tuple(c.t.trained.SITES)
ROOT = n.ROOT / "routing"
DONE = ROOT / "exports.json"
RAW, OFF, WIDE, LIVE, REVERSE = ARMS = ("restricted", "off", "wide", "live", "reverse")
RIDGE = 0.01
COUNT = len(SITES) * 4 * (f.WIDTH + f.HIDDEN)


def key(k, arm):
    if k not in LAYOUTS or arm not in ARMS:
        raise ValueError("Unknown edit")
    return k + "-" + arm


def path(k, arm):
    return ROOT / (key(k, arm) + ".gguf")


def config():
    return {
        "program": checksum(Path(__file__)),
        "metric": checksum(Path(s.__file__)),
        "inputs": s.config(),
        "sites": list(SITES),
        "ridge": RIDGE,
        "width": f.WIDTH,
    }


def solve(x, d):
    """Minimum regularized change to the four inputs, in the sample basis."""
    import torch

    if (
        x.ndim != 2
        or d.shape != (len(x), 4)
        or len(x) == 0
        or not all(torch.isfinite(z).all() for z in (x, d))
    ):
        raise ValueError("Invalid response")
    gram = (x @ x.T).double()
    penalty = RIDGE * gram.diagonal().mean()
    if not penalty > 0:
        raise ValueError("No input energy")
    gram.diagonal().add_(penalty)
    chol = torch.linalg.cholesky(gram)
    coef = torch.cholesky_solve(d.double(), chol)
    delta = (coef.T @ x.double()).to(x.dtype)
    resid = x.T @ (x @ delta.T - d) + penalty * delta.T
    if (
        not torch.isfinite(delta).all()
        or torch.linalg.norm(resid) > 3e-3 * torch.linalg.norm(x.T @ d) + 1e-7
    ):
        raise ValueError("Unstable ridge solve")
    return delta


def corrections(wide, live, reference, prior):
    if (
        wide.shape != live.shape
        or reference.shape != (*wide.shape[:2], 4)
        or prior.shape != (4, wide.shape[-1])
    ):
        raise ValueError("Wrong retained channels")
    scale = s.weights(reference.cpu().numpy(), True)
    target = s.transform(reference, scale)
    results = {RAW: prior, OFF: 0 * prior}
    for arm, inputs in ((WIDE, wide), (LIVE, live)):
        x = s.transform(inputs, scale)
        delta = solve(x, target - x @ prior.T)
        results[arm] = prior + delta
        if arm == LIVE:
            results[REVERSE] = prior - delta
    return {k: w.cpu().numpy().astype("<f2") for k, w in results.items()}


def measure(x, y, rows, base):
    import numpy as np

    a = x[0, 512:].astype("d") @ rows.astype("d").T
    ref = y[0, 512:].astype("d")
    err = a - ref
    return [
        *f.losses(ref, err),
        float(np.sum(err[-64:] ** 2) / np.sum(ref[-64:] ** 2)),
        float(
            np.linalg.norm(rows.astype("d") - base) / np.linalg.norm(base.astype("d"))
        ),
    ]


def records(file=DONE):
    d = c.load(file, config())
    want = {key(k, arm) for k in LAYOUTS for arm in ARMS}
    if (
        set(d["checks"]) != want
        or set(d["files"]) != want
        or len(set(d["files"].values())) != len(want)
        or not 0 < d["bytes"] < p.files()["files"][p.LOCAL]["extra"]
    ):
        raise ValueError("Incorrect adapter inventory")
    for k in LAYOUTS:
        for arm in ARMS:
            rows = d["checks"][key(k, arm)]
            if (
                len(rows) != len(SITES)
                or any(
                    len(row) != 4 or not all(math.isfinite(x) and x >= 0 for x in row)
                    for row in rows
                )
                or path(k, arm).stat().st_size != d["bytes"]
            ):
                raise ValueError("Wrong deployment")
            if arm == OFF and any(
                not all(abs(x - 1) < 1e-10 for x in row) for row in rows
            ):
                raise ValueError("Nonzero disabled adapter")
        for a, b in zip(
            d["checks"][key(k, LIVE)], d["checks"][key(k, REVERSE)], strict=True
        ):
            if not a[-1] > 0 or abs(b[-1] / a[-1] - 1) > 0.01:
                raise ValueError("Unmatched size")
    return d


def build():
    if DONE.exists():
        return records()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "3"
    import numpy as np
    import torch

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    torch.set_float32_matmul_precision("highest")
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    cap.a.checked()
    cap.a.native.checked()
    c.verify_source()
    gg = bit_tensors.library()
    original = load(gg, c.TOOL)
    if (
        set(original) != {name for j in SITES for name in f.names(j)}
        or len(SITES) != 16
    ):
        raise ValueError("Unknown adapter")
    _, end = p.measurements()
    prior = np.memmap(cap.a.BINARY, dtype="<f4", mode="r", shape=(768, 25, 5, f.FULL))
    cuts = p.files()["layers"]
    checks = {}
    files = {}
    sizes = set()

    def gpu(x):
        return torch.tensor(x, device="cuda", dtype=torch.float32)

    for k in LAYOUTS:
        p.verify(k)
        cap.checked(k)
        small = cap.measurements(k)
        tool = load(gg, p.paths(k)[1])
        mats = {arm: {} for arm in ARMS}
        for arm in ARMS:
            checks[key(k, arm)] = []
        for i in SITES:
            l, r = f.names(i)
            deleted = cuts[i]["scores"][k]["drop"]
            keep = f.columns([j for j in range(f.GROUPS) if j not in deleted])
            a = original[l][:, keep]
            b = original[r]
            if not np.array_equal(tool[l][:4], a) or not np.array_equal(
                tool[r][:, :4] / 8, b
            ):
                raise ValueError("Changed base")
            full = gpu(s.ordered(end, prior, i))
            y = full @ gpu(original[l]).T
            wide = full.index_select(2, torch.tensor(keep, device=full.device))
            x = s.ordered(*small, i)
            for arm, rows in corrections(wide, gpu(x), y, gpu(a)).items():
                if not np.isfinite(rows).all():
                    raise ValueError("Nonfinite projection")
                mats[arm].update({l: rows, r: b})
                checks[key(k, arm)].append(measure(x, y.cpu().numpy(), rows, a))
            print("Recalibrated", k, i, flush=True)
        for arm, mat in mats.items():
            dest = path(k, arm)
            save_adapter(gg, dest, mat, len(SITES) * 2)
            back = load(gg, dest)
            if (
                back.keys() != original.keys()
                or sum(x.size for x in back.values()) != COUNT
                or any(back[j].tobytes() != x.tobytes() for j, x in mat.items())
            ):
                raise ValueError("Changed factors")
            sizes.add(dest.stat().st_size)
            files[key(k, arm)] = checksum(dest)
    if len(sizes) != 1 or config() != cfg:
        raise ValueError("Size or source changed")
    c.save(DONE, cfg, {"files": files, "checks": checks, "bytes": sizes.pop()}, records)


def job():
    from campaign import Work

    return Work(
        "route-realign",
        DONE,
        ("./torch-run", "dense_route_fit.py"),
        tuple(cap.marker(k) for k in LAYOUTS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
