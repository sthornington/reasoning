"""Test whether eight internal coordinates outperform a supplied scalar score."""

import math
import sys
from pathlib import Path

import dense_interior_direct as d
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, net = d.t, d.net
ROOT = d.ROOT / "components"
PATCH = ROOT / "components.bin"
READY = ROOT / "prepared.json"
DONE = ROOT / "measure.json"
ARMS = ("score", "residual", "centered", "joint", "triple", "reverse", "scrambled")
SEED = 374587


def contrasts(y):
    import numpy as np

    if y.ndim != 2 or not len(y) or len(y) % 4 or not np.isfinite(y).all():
        raise ValueError("Invalid quartet features")
    basis = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
    values = y.reshape(-1, 4, y.shape[1])
    parts = np.einsum("ab,ibc->aic", basis, values) * 0.25
    if not np.allclose(
        np.einsum("ab,aic->ibc", basis, parts), values
    ) or not math.isclose(
        float(np.sum(values**2)), float(4 * np.sum(parts**2)), rel_tol=1e-7
    ):
        raise ValueError("Failed quartet reconstruction")
    return parts


def summarize(supplied, pred):
    import numpy as np

    parts = contrasts(pred)
    z = t.joint(supplied)
    norm = np.linalg.norm
    a, b, c = norm(pred), norm(parts[-1]), norm(z)
    if not min(a, b, c) > 0:
        raise ValueError("Degenerate contrast")
    return [
        *[float(4 * norm(v) ** 2 / a**2) for v in parts],
        float(np.sum(parts[-1] * z) / (b * c)),
        float(b / c),
    ]


def decompose(supplied, pred, score, n):
    import numpy as np

    if (
        supplied.shape != pred.shape
        or score.shape != (len(supplied),)
        or n % 4
        or n < 8
        or n > len(pred)
    ):
        raise ValueError("Unpaired components")
    first, _, _, joint = contrasts(pred)

    def expand(z):
        return (z[:, None, :] * np.array([1, -1, -1, 1])[None, :, None]).reshape(
            pred.shape
        )

    if not np.allclose(supplied, expand(t.joint(supplied))):
        raise ValueError("Expected interaction targets")
    x = (t.joint(score[:, None]) * [1, -1, -1, 1]).ravel()
    fit = x[:n]
    if not np.linalg.norm(fit) > 1e-10:
        raise ValueError("Teacher scores are constant")
    raw = np.outer(x, fit @ supplied[:n] / (fit @ fit))
    if not np.linalg.norm(raw[:n]) > 1e-10:
        raise ValueError("Inadequate training contrast")
    scalar = raw * (np.linalg.norm(supplied[:n]) / np.linalg.norm(raw[:n]))
    centered = pred - np.repeat(first, 4, axis=0)
    j = expand(joint)
    perm = np.random.default_rng(SEED).permutation(j.shape[1])
    result = np.stack(
        [scalar, supplied - raw, centered, j, 3 * j, -3 * j, 3 * j[:, perm]], axis=1
    )
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite components")
    return result.astype("<f4")


def config():
    return {
        "program": checksum(Path(__file__)),
        "seed": SEED,
        "arms": list(ARMS),
        "direct": read(d.DONE)["digest"],
        "patches": read(d.READY)["digest"],
        "parent": d.config(),
    }


def ready(file=READY):
    data = d.study.load(file, config())
    if (
        PATCH.stat().st_size != len(d.cases()) * len(ARMS) * net.DIM * 4
        or checksum(PATCH) != data["sha256"]
        or set(data["parts"]) != set(t.SPLITS)
        or any(
            len(z) != 6
            or not math.isclose(sum(z[:4]), 1.0, abs_tol=1e-6)
            or not all(0 <= x <= 1.000001 for x in z[:4])
            or not abs(z[4]) <= 1.000001
            or not 0 <= z[5] < 1e6
            for z in data["parts"].values()
        )
    ):
        raise ValueError("Invalid component table")
    return data


def prepare():
    if READY.exists():
        ready()
        return
    import numpy as np

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    d.measured()
    d.ready()
    t.complete()
    patches = np.memmap(
        d.PATCH, dtype="<f4", mode="r", shape=(len(d.cases()), len(d.ARMS), net.DIM)
    )
    given = patches[:, 0].astype("d")
    predicted = patches[:, -1].astype("d")
    panels = t.panels()
    scores = []
    parts = {}
    start = 0
    for split, items in panels.items():
        draws = read(t.marker(split))["data"]["runs"]
        scores.extend(np.asarray([r[t.s.OPEN] for r in draws]).mean(axis=0))
        ids = slice(start, start + len(items))
        parts[split] = summarize(given[ids], predicted[ids])
        start += len(items)
    result = decompose(given, predicted, np.asarray(scores), len(panels[t.FIT]))
    result.tofile(PATCH)
    d.study.save(READY, cfg, {"sha256": checksum(PATCH), "parts": parts}, ready)
    print("Verified seven comparisons", len(result), flush=True)


def checked(file=DONE):
    data = d.study.load(file, config())
    prior = read(d.DONE)
    if (
        digest(prior["data"]) != prior["digest"]
        or data["prepared"] != read(READY)["digest"]
        or len(data["rows"]) != len(d.cases())
        or not 0 < data["seconds"] < 1e6
        or any(
            len(a) != 1 + len(ARMS) or a[0] != b[0]
            for a, b in zip(data["rows"], prior["data"]["rows"], strict=True)
        )
    ):
        raise ValueError("Changed compact baseline")
    return data


def run():
    if DONE.exists():
        checked()
        return
    cfg = config()
    ready()
    base = net.model(d.f.BASE)
    before = cfg["parent"]["model"]["model"]
    if checksum(base) != before:
        raise ValueError("Wrong compact weights")
    data = net.execute(
        d.f.BASE, d.cases(), [d.f.LAYER] * len(ARMS), PATCH, "interior-components"
    )
    if checksum(base) != before:
        raise ValueError("Model changed")
    data["prepared"] = read(READY)["digest"]
    d.study.save(DONE, cfg, data, checked)
    print(
        "Verified diagnostic interventions", len(data["rows"]), "questions", flush=True
    )


def jobs():
    from campaign import Work

    yield Work(
        "components-prepare",
        READY,
        ("./torch-run", "dense_component.py", "prepare"),
        (d.DONE,),
    )
    yield Work(
        "components-test",
        DONE,
        (*net.n.job().command[:-1], "dense_component.py", "run"),
        (READY,),
    )


if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]]()
