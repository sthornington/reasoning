"""Fit a single database readout to the question by card interaction."""

import math
import random
import sys

import rule_card_grid as grid
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

w = grid.w
trace = grid.trace
ROOT = grid.ROOT
DONE = ROOT / "adapters.json"
ARMS = ("grid-match", "grid-plain", "grid-lift", "grid-sign", "grid-mid")
INTACT = tuple(k.replace("grid-", "intact-") for k in ARMS)
SEED = 160502
GAIN = 4
TARGET = (1.0, -2.0)


def manifest(arm):
    return grid.folder(arm) / "adapters.json"


def job(arm=grid.BASE):
    from campaign import Work

    return Work(
        "rule-card-interaction" + ("-intact" if arm == "repeat" else ""),
        manifest(arm),
        ("./torch-run", "rule_card_interaction.py", arm),
        (grid.capture(arm),),
    )


def path(k):
    if k not in (*ARMS, *INTACT):
        raise ValueError("Unknown interaction")
    return grid.folder("repeat" if k in INTACT else grid.BASE) / (k + ".gguf")


def config(arm=grid.BASE):
    cfg = w.config(late=True)
    return {
        "version": 1,
        "model": read(trace.marker(arm))["config"]["model"],
        "ids": cfg["ids"],
        "layer": 25 - trace.ARMS[arm],
        "penalty": cfg["penalty"],
        "gain": GAIN,
        "target": list(TARGET),
        "seed": SEED,
        "arms": list(INTACT if arm == "repeat" else ARMS),
        "input": digest(read(grid.capture(arm))),
    }


def transform(x, scale):
    import numpy as np

    if x.ndim != 2 or not len(x) or len(x) % 4 or not np.isfinite(x).all() or scale < 1:
        raise ValueError("Invalid grid")
    v = np.array([-1.0, 1.0, 1.0, -1.0])
    view = x.reshape(-1, 4, x.shape[1])
    contrast = (v @ view) / 4
    return (view + (scale - 1) * v[None, :, None] * contrast[:, None, :]).reshape(
        x.shape
    )


def solve(x, margin):
    import numpy as np

    if (
        x.ndim != 2
        or not len(x)
        or len(x) % 8
        or margin.shape != (len(x),)
        or not np.isfinite(margin).all()
    ):
        raise ValueError("Missing margins")
    y = np.tile([-1.0, 1.0, 1.0, -1.0], len(x) // 4)
    flipped = y * np.repeat(
        random.Random(SEED).sample([1, -1] * (len(x) // 8), len(x) // 4), 4
    )
    mid = (TARGET[0] + TARGET[1]) / 2
    span = (TARGET[0] - TARGET[1]) / 2
    targets = np.column_stack(
        [mid + span * y - margin, mid + span * flipped - margin, mid - margin]
    )
    lifts = 2 * (1 + y)
    penalty = w.p.PENALTY * np.mean((x * x).sum(1))
    if not 0 < penalty < np.inf:
        raise ValueError("Singular training features")

    def fit(z, t):
        gram = z @ z.T
        gram.flat[:: len(z) + 1] += penalty
        return z.T @ np.linalg.solve(gram, t)

    a = fit(transform(x, GAIN), transform(targets, GAIN))
    b = fit(x, np.column_stack([targets[:, 0], lifts]))
    return dict(zip(ARMS, (a[:, 0], b[:, 0], b[:, 1], a[:, 1], a[:, 2]), strict=True))


def features(raw, head):
    import numpy as np

    x = raw[:, -1, :8448].astype("d")
    hidden = raw[:, -1, 8448:].astype("d")
    rms = np.sqrt(np.mean(hidden**2, axis=1) + 1e-5)
    scores = hidden @ head.T / rms[:, None]
    margin = scores[:, 0] - np.max(scores[:, 1:], axis=1)
    return x / rms[:, None], margin, rms


def checked(k=None, *, arm=grid.BASE):
    if k is not None:
        arm = "repeat" if k in INTACT else grid.BASE
    policies = INTACT if arm == "repeat" else ARMS
    doc = read(manifest(arm))
    files = doc["files"]
    if (
        doc["config"] != config(arm)
        or digest(files) != doc["digest"]
        or set(files) != set(policies)
        or len({v["sha256"] for v in files.values()}) != len(policies)
    ):
        raise ValueError("Changed grid fits")
    for name in policies if k is None else (k,):
        f = files[name]
        if (
            checksum(path(name)) != f["sha256"]
            or f["parameters"] != w.COUNT
            or f["bytes"] != path(name).stat().st_size
            or not 0 <= f["error"] < 0.01
            or not 0 < f["norm"] < math.inf
        ):
            raise ValueError("Invalid grid file")
    return files


def run(arm=grid.BASE):
    import numpy as np

    grid.checked(True, arm)
    cfg = config(arm)
    model = trace.t.study(arm).path(arm)
    g, head = w.read_head(model, cfg)
    raw = np.memmap(grid.features(arm), mode="r", dtype="<f4").reshape(
        grid.N, 26 - trace.ARMS[arm], trace.STRIDE
    )
    z, margin, rms = features(raw, head)
    fits = solve(z, margin)
    target = np.array([1.0, 0.0, 0.0, 0.0])
    col = head.T @ np.linalg.solve(head @ head.T, target)
    if not np.allclose(head @ col, target, atol=1e-7):
        raise ValueError("Changed output projection")
    files = {}
    for k, a in zip(cfg["arms"], fits.values(), strict=True):
        info = w.export_factor(g, path(k), cfg["layer"], z * rms[:, None], a, col)
        info["norm"] = float(np.linalg.norm(a) * np.linalg.norm(col))
        files[k] = info
        print("Verified", k, info["bytes"])
    if checksum(model) != cfg["model"] or cfg != config(arm):
        raise ValueError("Changed inputs")
    write(manifest(arm), {"config": cfg, "files": files, "digest": digest(files)})
    checked(arm=arm)


if __name__ == "__main__":
    run(*sys.argv[1:])
