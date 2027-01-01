"""Fit the same eight rows after varying fact wording and question wording independently."""

import math
import sys
from pathlib import Path

import dense_three_mix as inputs
import dense_three_rephrase_fit as old
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = inputs.ROOT / "heads"
prior, cap, START, W = old.prior, old.cap, old.START, old.W
data, UNITS, CUTS = old.data, old.UNITS, old.CUTS
BASE, RESET, JOINT = old.BASE, old.RESET, old.factors.JOINT
ROTATE, FULL, SHUFFLE = EDITS = ("rotate", "four", "scramble")
ORDER = (BASE, JOINT, *EDITS, RESET)
solver = old.factors.source.solver
store = old.store


def marker(cut):
    if cut not in CUTS:
        raise ValueError("Unknown student")
    return ROOT / (cut + ".json")


def head(cut, a):
    if a in (BASE, JOINT, RESET, old.ORIGINAL, old.factors.GATE, old.factors.VALUE):
        return old.head(cut, a)
    if a not in EDITS:
        raise ValueError("Unknown alignment")
    return marker(cut).with_name(cut + "-" + a + ".head")


def config(cut):
    return {
        "script": checksum(SCRIPT),
        "source": [checksum(m.SCRIPT) for m in (inputs, old)],
        "earlier": read(old.marker(cut))["digest"],
        "training": [
            read(inputs.instrument().marker(p, cut))["digest"] for p in inputs.PANELS
        ],
        "ridge": solver.RIDGE,
    }


def checked(cut, file=None):
    doc = store.load(file or marker(cut), config(cut))
    old.checked(cut)
    ref = head(cut, old.ORIGINAL).read_bytes()
    if (
        set(doc["files"]) != set(EDITS)
        or len({v[0] for v in doc["files"].values()}) != len(EDITS)
        or not 0 <= doc["error"] < 1e-5
    ):
        raise ValueError("Incorrect reconstruction or incomplete edits")
    for a, (sha, change, drift) in doc["files"].items():
        path = head(cut, a)
        raw = path.read_bytes()
        if (
            raw == ref
            or len(raw) != len(ref)
            or raw[: -32 * W] != ref[: -32 * W]
            or checksum(path) != sha
            or not 0 < change < math.inf
            or not 0 <= drift < 1e-4
        ):
            raise ValueError("Changed comparison, protected commands or model budget")
    if not math.isclose(doc["files"][FULL][1], doc["files"][SHUFFLE][1], rel_tol=1e-5):
        raise ValueError("Mismatched negative control")
    return doc


def matrix(cut, a):
    import numpy as np

    return (
        np.frombuffer(head(cut, a).read_bytes()[-32 * W :], "<f4")
        .reshape(8, W)
        .T.astype(float)
    )


def states(path):
    import numpy as np

    n = data.N
    raw = np.fromfile(path, "<f4", count=n * (W + 12)).reshape(n, -1).astype(float)
    x, u, g, products = np.split(raw, [W, W + 4, W + 8], axis=1)
    if not np.isfinite(raw).all() or not np.allclose(
        g * np.exp(-np.logaddexp(0.0, -g)) * u, products, rtol=2e-4, atol=2e-4
    ):
        raise ValueError("Invalid gate or value order")
    return x, np.column_stack([g, u])


def partners(keys):
    """Give each group of three codes each partner once, independent of the answer."""
    import numpy as np

    codes = tuple(data.s.CODES)
    return np.asarray([1 + (k[1] + codes.index(k[6])) % 3 for k in keys])


def ridge(z, rhs):
    """Primal equivalent of the original dual fit at the same relative ridge."""

    gram = z.T @ z
    return old.factors.source.solve(gram, z.T @ rhs, solver.RIDGE * z.shape[1] / len(z))


def learn(x, h, guard, w, keys):
    import numpy as np

    n = len(keys)
    if (
        not n
        or x.ndim != 3
        or x.shape[:2] != (4, n)
        or h.shape != (4, n, 8)
        or w.shape != (x.shape[2], 8)
    ):
        raise ValueError("Need four views of the same decisions")
    z = solver.project(x.reshape(4 * n, -1), guard).reshape(x.shape)
    current = h + x @ w
    delta = current[0] - current
    # Keep the same number of histories as Joint while balancing what changed.
    choice = partners(keys)
    ids = np.arange(n)
    balanced = ridge(
        np.vstack([z[0], z[choice, ids]]), np.vstack([delta[0], delta[choice, ids]])
    )
    control = ridge(z[:2].reshape(2 * n, -1), delta[:2].reshape(2 * n, 8))
    wrong = old.factors.transfer.shuffle([(k[0], k[5], k[6]) for k in keys])
    bad = current[0, wrong] - current
    bad[0] = 0
    target = np.concatenate((delta, bad), axis=2).reshape(4 * n, 16)
    four, shuffled = np.split(ridge(z.reshape(4 * n, -1), target), 2, axis=1)
    if min(np.linalg.norm(four), np.linalg.norm(shuffled)) <= 0:
        raise ValueError("Degenerate alignment")
    shuffled *= np.linalg.norm(four) / np.linalg.norm(shuffled)
    return {
        a: (w + v).astype("<f4")
        for a, v in zip(
            (JOINT, *EDITS), (control, balanced, four, shuffled), strict=True
        )
    }


def run(cut):
    if marker(cut).exists():
        return checked(cut)
    import numpy as np

    old.checked(cut)
    cfg = config(cut)
    x, h, _, guard = old.load(cut)
    more = [states(inputs.instrument().stage(p, cut).checked()) for p in inputs.PANELS]
    index = data.pairs(data.questions())
    w = matrix(cut, old.ORIGINAL)
    coefs = learn(
        np.stack([*x, *(a for a, _ in more)]),
        np.stack([*h, *(b for _, b in more)]),
        guard,
        w,
        sorted(index, key=index.get),
    )
    error = float(np.max(np.abs(matrix(cut, JOINT) - coefs[JOINT])))
    ROOT.mkdir(exist_ok=True, parents=True)
    prefix = head(cut, old.ORIGINAL).read_bytes()[: -32 * W]
    doc = {"error": error, "files": {}}
    for a in EDITS:
        path = head(cut, a)
        path.write_bytes(prefix + coefs[a].T.tobytes())
        restored = matrix(cut, a)
        if not np.array_equal(restored, coefs[a]):
            raise ValueError("Serialization error")
        change = restored - w
        doc["files"][a] = [
            checksum(path),
            float(np.linalg.norm(change)),
            float(np.max(np.abs(guard @ change))),
        ]
    if config(cut) != cfg:
        raise ValueError("Changed training inputs")
    store.save(marker(cut), cfg, doc, lambda p: checked(cut, p))
    print(
        cut,
        "joint error",
        error,
        "max protected drift",
        max(v[2] for v in doc["files"].values()),
        flush=True,
    )


def jobs():
    from campaign import Work

    for cut in CUTS:
        yield Work(
            "mix-fit-" + cut,
            marker(cut),
            ("flock", ".local/twin-fit.lock", "./run-block-cut", "--mix-fit", cut),
            (
                old.marker(cut),
                *(inputs.instrument().marker(p, cut) for p in inputs.PANELS),
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (cut,) = sys.argv[1:]
        run(cut)
