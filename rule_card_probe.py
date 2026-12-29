"""Compare card presence readouts across layers, compression and wording."""

import random
import sys

import rule_card_trace as trace
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

SEED = 119031
PENALTY = 0.01
METHODS = ("Matched", "Permuted")
TYPES = ("FFN", "Residual")
PANELS = {
    "Fit folds": (0, 96),
    "Other exhibits": (96, 288),
    "Catalog B": (288, 384),
    "Familiar": (384, 480),
    "Reworded": (480, 576),
}


def marker(k):
    return trace.root(k) / "decoding.json"


def job(k):
    from campaign import Work

    return Work(
        "rule-card-probe-" + k,
        marker(k),
        ("./torch-run", "rule_card_probe.py", k),
        (trace.marker(k),),
    )


def config(k):
    raw = read(trace.marker(k))
    if raw["digest"] != digest(raw["data"]) or raw["config"]["arm"] != k:
        raise ValueError("Wrong input")
    return {
        "version": 1,
        "trace": digest(raw),
        "seed": SEED,
        "ridge": PENALTY,
        "layers": 26 - trace.ARMS[k],
    }


def labels():
    import numpy as np

    first = np.tile([1.0, 1.0, -1.0, -1.0], 24)
    signs = np.repeat(random.Random(SEED).sample([1.0, -1.0] * 12, 24), 4)
    return np.column_stack([first, first * signs])


def normalized_gram(x):
    import numpy as np

    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or len(a) != trace.COUNT or not np.isfinite(a).all():
        raise ValueError("Invalid features")
    scale = np.sqrt(np.mean(a * a, axis=1, keepdims=True))
    if np.any(scale <= 0):
        raise ValueError("Empty activation")
    z = a / scale
    return z @ z[:96].T / a.shape[1]


def predict(gram, target, fit, check):
    import numpy as np

    if set(fit) & set(check) or not len(fit) or max(fit) >= 96 or min(fit) < 0:
        raise ValueError("Unmatched split")
    col = gram[:, fit]
    centered = col - col[fit].mean(0, keepdims=True)
    centered -= centered.mean(1, keepdims=True)
    kernel = centered[fit]
    lam = PENALTY * np.trace(kernel) / len(fit)
    if not lam > 0:
        raise ValueError("Singular features")
    kernel.flat[:: len(fit) + 1] += lam
    y = target[fit]
    intercept = y.mean(0)
    return centered[check] @ np.linalg.solve(kernel, y - intercept) + intercept


def metrics(values):
    import numpy as np

    data = np.asarray(values).reshape(-1, 4)
    # Numerical noise from the linear solve must not break ties.
    data = data.round(decimals=10)
    if not data.size or not np.isfinite(data).all():
        raise ValueError("Invalid decisions")
    hit = (data > 0) == np.array([True, True, False, False])
    return [
        int(hit.sum()),
        int((data[:, :2] > data[:, 3:1:-1]).sum()),
        int(hit.all(1).sum()),
        int(hit[:, :2].sum()),
        int(hit[:, 2:].sum()),
    ]


def decide(gram):
    import numpy as np

    y = labels()
    result = np.empty((trace.COUNT, 2))
    allfit = np.arange(96)
    for exhibit in range(6):
        hold = allfit // 16 == exhibit
        result[allfit[hold]] = predict(gram, y, allfit[~hold], allfit[hold])
    result[96:] = predict(gram, y, allfit, np.arange(96, trace.COUNT))
    return [
        {name: metrics(result[a:z, i]) for name, (a, z) in PANELS.items()}
        for i in (0, 1)
    ]


def choose(sites):
    return [
        max(range(len(sites)), key=lambda j: tuple(sites[j][method]["Fit folds"][:2]))
        for method in range(len(METHODS))
    ]


def validate(cfg, data):
    sites = data["sites"]
    if len(sites) != cfg["layers"] * 2 or data["selected"] != choose(sites):
        raise ValueError("Changed site selection")
    for records in sites:
        if len(records) != 2:
            raise ValueError("Missing control")
        for rec in records:
            if set(rec) != set(PANELS):
                raise ValueError("Missing panel")
            for panel, (a, z) in PANELS.items():
                n = z - a
                count, ordered, allfour, missing, present = rec[panel]
                if (
                    not 0 <= missing <= n // 2
                    or not 0 <= present <= n // 2
                    or count != missing + present
                    or not 0 <= ordered <= n // 2
                    or not 0 <= allfour * 4 <= count
                    or count > n * 3 // 4 + allfour
                ):
                    raise ValueError("Inconsistent probe")


def checked(k):
    doc = read(marker(k))
    cfg = config(k)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Altered probe")
    validate(cfg, doc["data"])
    return doc["data"]


def run(k):
    import numpy as np

    cfg = config(k)
    path = trace.root(k) / "features.bin"
    expected = read(trace.marker(k))["data"]["trace"]
    if checksum(path) != expected:
        raise ValueError("Trace changed")
    features = np.memmap(path, dtype="<f4", mode="r").reshape(
        trace.COUNT, cfg["layers"], trace.STRIDE
    )
    sites = []
    for layer in range(cfg["layers"]):
        for where in (slice(0, 8448), slice(8448, None)):
            sites.append(decide(normalized_gram(features[:, layer, where])))
        print("Measured", k, layer, flush=True)
    if checksum(path) != expected or cfg != config(k):
        raise ValueError("Inputs changed")
    data = {"sites": sites, "selected": choose(sites)}
    validate(cfg, data)
    write(marker(k), {"config": cfg, "digest": digest(data), "data": data})
    checked(k)
    print("Verified readout", k)


if __name__ == "__main__":
    run(sys.argv[1])
