"""Calibrate paired weight edits and verify the saved single-prompt controls."""

import math
import sys
from pathlib import Path

import dense_three_rephrase as inputs
import dense_three_rephrase_math as factors
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = inputs.ROOT / "heads"
src = inputs.selected.fit
prior, cap, START, W = src.prior, src.cap, src.START, src.W
data, UNITS, CUTS = src.data, src.UNITS, src.CUTS
BASE, RESET, ORIGINAL, ORDER, EDITS = (
    factors.BASE,
    factors.RESET,
    factors.ORIGINAL,
    factors.ORDER,
    factors.EDITS,
)
store = prior.fitted.local.STORE
VIEWS = ("first", "second", "paired")


def marker(cut):
    if cut not in CUTS:
        raise ValueError("Unknown deployment")
    return ROOT / (cut + ".json")


def head(cut, a):
    p = marker(cut)
    if a in (BASE, RESET, ORIGINAL):
        return src.head(cut, a)
    if a not in EDITS:
        raise ValueError("Unregistered paired fit")
    return p.with_name(cut + "-" + a + ".head")


def config(cut):
    return {
        "script": checksum(SCRIPT),
        "implementation": [
            checksum(Path(m.__file__))
            for m in (
                factors,
                factors.source,
                factors.source.solver,
                factors.transfer,
                inputs,
                inputs.recorder,
                inputs.selected.study.source,
                inputs.selected.source,
                src.scores,
                src.gate,
            )
        ],
        "original": read(inputs.selected.study.marker(cut))["digest"],
        "first": read(cap.marker(cut))["digest"],
        "second": read(inputs.instrument().marker(inputs.SHIFT, cut))["digest"],
        "teacher": read(cap.long.DEST)["digest"],
        "commands": read(cap.parent.marker(cut))["digest"],
        "base": checksum(head(cut, BASE)),
        "shared": checksum(head(cut, ORIGINAL)),
        "ridge": factors.RIDGE,
        "step": factors.source.RATE,
    }


def halves(cut, a):
    raw = head(cut, a).read_bytes()
    return raw[-32 * W : -16 * W], raw[-16 * W :]


def checked(cut, file=None):
    doc = store.load(file or marker(cut), config(cut))
    orig = src.checked(cut)
    if (
        set(doc["files"]) != set(EDITS)
        or len({sha for sha, _, _ in doc["files"].values()}) != len(EDITS)
        or set(doc["held"]) != set(ORDER[:-1])
        or not 0 <= doc["error"] < 1e-5
    ):
        raise ValueError("Incomplete paired fit")
    base = head(cut, BASE).read_bytes()
    for a, (sha, d, n) in doc["files"].items():
        raw = head(cut, a).read_bytes()
        if (
            raw == base
            or len(raw) != len(base)
            or raw[: -32 * W] != base[: -32 * W]
            or checksum(head(cut, a)) != sha
            or not 0 <= d < 1e-4
            or not 0 < n < math.inf
        ):
            raise ValueError("Wrong correction or protected input drift")
    halves_by_arm = {a: halves(cut, a) for a in ORDER[:-1]}
    g, v = halves_by_arm[ORIGINAL]
    g1, v1 = halves_by_arm[factors.JOINT]
    if (
        g == g1
        or v == v1
        or halves_by_arm[factors.GATE] != (g1, v)
        or halves_by_arm[factors.VALUE] != (g, v1)
        or halves_by_arm[factors.SIGNAL][0] != g
        or halves_by_arm[factors.HYBRID][0] != g1
    ):
        raise ValueError("Stored changes do not form matched controls")
    for a, splits in doc["held"].items():
        if set(splits) != set(VIEWS):
            raise ValueError("Missing training view")
        for p, counts in splits.items():
            if len(counts) != 5 or any(
                type(x) != int or not 0 <= x <= n
                for x, n in zip(counts, src.SIZES[:5], strict=True)
            ):
                raise ValueError("Unexpected held count")
            if (
                p == VIEWS[0]
                and a in (BASE, ORIGINAL)
                and counts != orig["held"][a]["total"][:5]
            ):
                raise ValueError("Single-view fit failed to reproduce")
        if any(
            b > min(x, y) for x, y, b in zip(*(splits[v] for v in VIEWS), strict=True)
        ):
            raise ValueError("Invalid intersection")
    return doc


def load(cut):
    import numpy as np

    x, h, w, guard = src.load(cut)
    path = inputs.instrument().stage(inputs.SHIFT, cut).checked()
    raw = (
        np.fromfile(path, "<f4", count=cap.N * (W + 12))
        .reshape(cap.N, -1)
        .astype(float)
    )
    y, u, g, product = np.split(raw, [W, W + 4, W + 8], axis=1)
    if not np.isfinite(raw).all() or not np.allclose(
        product, u * g * np.exp(-np.logaddexp(0.0, -g)), rtol=2.0e-4, atol=2.0e-4
    ):
        raise ValueError("Changed products")
    return np.stack([x, y]), np.stack([h, np.column_stack([g, u])]), w, guard


def counts(qs, h):
    signals = factors.source.solver.signal_and_jacobian(h)[0]
    signs = src.gate.signs(qs, signals)
    return src.scores.measure(
        qs, [[q.uid, s, 1, True, None] for q, s in zip(qs, signs, strict=True)]
    )[0]


def run(cut):
    if marker(cut).exists():
        return checked(cut)
    import numpy as np

    ROOT.mkdir(exist_ok=True, parents=True)
    inputs.selected.checked(cut)
    cfg = config(cut)
    x, h, w, guard = load(cut)
    qs, keys, votes, _ = src.observations(cut)
    held, files = factors.study(x, h, w, guard, keys, votes[0])
    old = (
        np.frombuffer(head(cut, ORIGINAL).read_bytes()[-32 * W :], "<f4")
        .reshape(8, W)
        .T
    )
    doc = {
        "error": float(np.max(np.abs(old - files[ORIGINAL]))),
        "files": {},
        "held": {},
    }
    for a in EDITS:
        p = head(cut, a)
        p.write_bytes(head(cut, BASE).read_bytes()[: -32 * W] + files[a].T.tobytes())
        restored = np.frombuffer(p.read_bytes()[-32 * W :], "<f4").reshape(8, W).T
        if not np.array_equal(restored, files[a]):
            raise ValueError("Storage drift")
        doc["files"][a] = [
            checksum(p),
            float(np.max(np.abs(guard @ (restored - w)))),
            float(np.linalg.norm(restored - old)),
        ]
    for a, (first, second) in held.items():
        left, right = counts(qs, first), counts(inputs.questions(), second)
        joint = {u: left[u] & right[u] for u in UNITS}
        doc["held"][a] = {
            v: [len(scores[u]) for u in UNITS]
            for v, scores in zip(VIEWS, (left, right, joint), strict=True)
        }
        print(cut, a, doc["held"][a], flush=True)
    if config(cut) != cfg:
        raise ValueError("Changed alignment")
    store.save(marker(cut), cfg, doc, lambda p: checked(cut, p))


def job(cut):
    from campaign import Work

    return Work(
        "rephrase-fit-" + cut,
        marker(cut),
        ("flock", ".local/twin-fit.lock", "./run-block-cut", "--paired-fit", cut),
        (
            inputs.instrument().marker(inputs.SHIFT, cut),
            inputs.selected.study.marker(cut),
            cap.marker(cut),
        ),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (name,) = sys.argv[1:]
        run(name)
