"""Fit one layer on Dual states, preserving the adapter rank and GGUF layout."""

import math
import sys
from pathlib import Path

import dense_shield13_capture as obs
import dense_shield13_math as m
from binding_portable import checksum
from width_study import read

p, e, a, c = obs.p, obs.e, obs.a, obs.c
SITE = obs.SITE
ROOT = obs.ROOT / "weights"


def marker(k):
    a.sizes(k)
    return ROOT / (k + ".json")


def path(k, arm):
    if arm not in m.ARMS:
        raise ValueError("Unknown intervention")
    return marker(k).with_name(k + "-" + arm + ".gguf")


def sources(k):
    return p.f.path(k, p.EDIT), e.adapter(k, e.HIGH)


def config(k):
    if read(e.marker(k))["config"]["sites"][0] != SITE or p.f.rank(k, SITE) != 4:
        raise ValueError("Unregistered site")
    return {
        "driver": checksum(Path(__file__)),
        "math": checksum(Path(m.__file__)),
        "observations": read(obs.marker(k))["digest"],
        "layout": k,
        "site": SITE,
        "base": read(obs.marker(k))["config"]["adapter"],
        "full": read(e.marker(k))["data"][e.HIGH]["sha256"],
        "span": e.spans()[k][str(SITE)],
        "ridge": m.RIDGE,
    }


def endpoints(k, cfg):
    before, after = sources(k)
    if checksum(before) != cfg["base"] or checksum(after) != cfg["full"]:
        raise ValueError("Input files changed")
    x, y = before.read_bytes(), after.read_bytes()
    if e.transfer(x, y, cfg["span"]) != y:
        raise ValueError("Endpoint differs beyond the selected weights")
    return x


def checked(k, file=None):
    cfg = config(k)
    doc = c.load(file or marker(k), cfg)
    before = endpoints(k, cfg)
    if (
        set(doc["sha"]) != set(m.ARMS)
        or set(doc["errors"]) != set(m.ARMS)
        or len({cfg["base"], cfg["full"], *doc["sha"].values()}) != 6
    ):
        raise ValueError("Missing or duplicate weights")
    penalty, scale, match = doc["fit"]
    if not 0 < penalty < math.inf or not 0 < scale < 1 or not abs(match - 1) < 1e-3:
        raise ValueError("Invalid fit")
    for arm, sha in doc["sha"].items():
        export = path(k, arm)
        data = export.read_bytes()
        if checksum(export) != sha or e.transfer(data, before, cfg["span"]) != before:
            raise ValueError("Changed export")
        scores = doc["errors"][arm]
        if len(scores) != 3 or not all(0 <= z < math.inf for z in scores):
            raise ValueError("Missing error")
    return doc


def run(k):
    import numpy as np
    import torch

    import bit_tensors
    from dense_count_fit import load

    if marker(k).exists():
        return checked(k)
    obs.checked(k)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(k)
    orig = endpoints(k, cfg)
    start, n = cfg["span"]
    gg = bit_tensors.library()
    left, right = a.p.f.names(SITE)
    base, full = (load(gg, file) for file in sources(k))
    if (
        not np.array_equal(base[right], full[right])
        or base[left].shape != (4, a.sizes(k))
        or base[right].shape != (3072, 4)
    ):
        raise ValueError("Changed factor layout")

    def gpu(x):
        return torch.tensor(np.array(x, copy=True), device="cuda", dtype=torch.double)

    x = np.memmap(
        obs.marker(k).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(obs.N, 6, a.sizes(k)),
    )
    train, held = m.panels(gpu(x))
    b, h, out = gpu(base[left]), gpu(full[left]), gpu(base[right])
    updates, fit = m.learn(train, b, h)
    sha = {}
    models = {}
    for arm, matrix in updates.items():
        dst = path(k, arm)
        tmp = dst.with_suffix(".pending")
        block = matrix.half().cpu().numpy().tobytes()
        if len(block) != n:
            raise ValueError("Invalid length")
        tmp.write_bytes(orig[:start] + block + orig[start + n :])
        restored = load(gg, tmp)
        if set(restored) != set(base) or any(
            not np.array_equal(restored[key], val)
            for key, val in base.items()
            if key != left
        ):
            raise ValueError("Different tensors")
        models[arm] = gpu(restored[left])
        if (
            not torch.equal(models[arm], matrix)
            or e.transfer(tmp.read_bytes(), orig, cfg["span"]) != orig
        ):
            raise ValueError("Reload failed")
        sha[arm] = checksum(tmp)
        if dst.exists() and checksum(dst) != sha[arm]:
            raise ValueError("Conflicting export")
        tmp.replace(dst)
    errors = m.measure(held, b, h, out, models)
    doc = {"fit": fit, "sha": sha, "errors": errors}
    c.save(marker(k), cfg, doc, lambda z: checked(k, z))
    print(
        "Verified",
        k,
        {arm: round(m.weighted(z), 5) for arm, z in errors.items()},
        flush=True,
    )


def jobs():
    from campaign import Work

    for k in a.LAYOUTS:
        yield Work(
            "shield-fit-" + k,
            marker(k),
            ("./torch-run", "dense_shield13_fit.py", k),
            (obs.marker(k), e.marker(k)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
