"""Fit a shared comparison and test the role of the unrequested teacher answer."""

import math
import sys
from pathlib import Path

import dense_three_crossed_report as scores
import dense_three_gate_report as gate
import dense_three_twin_capture as cap
import dense_three_twin_math as factors
from binding_portable import checksum
from dense_switch_fit import response
from width_study import read

SCRIPT = Path(__file__)
ROOT = cap.ROOT / "heads"
prior = cap.earlier
data = cap.data
BASE, RESET, EDITS, ORDER = factors.BASE, factors.RESET, factors.EDITS, factors.ORDER
START = prior.fitted.repair.SIGNAL
CUTS = cap.CUTS
W = cap.parent.ref.W
UNITS = ("answer", "flip", "stable", "both", "all")
SIZES = (1536, 768, 768, 384, 128, 384, 384, 384, 384)


def marker(cut):
    if cut not in CUTS:
        raise ValueError("Unknown base")
    return ROOT / (cut + ".json")


def head(cut, a):
    if a not in ORDER:
        raise ValueError("Unknown transfer")
    if a in (BASE, RESET):
        return prior.head(cut, START)
    return marker(cut).with_name(cut + "-" + a + ".head")


def config(cut):
    return {
        "script": checksum(SCRIPT),
        "programs": [
            checksum(Path(x.__file__))
            for x in (factors, factors.solver, cap, prior, data, cap.long, scores, gate)
        ],
        "start": checksum(head(cut, BASE)),
        "states": read(cap.marker(cut))["digest"],
        "control": read(prior.marker(prior.CROSS, cut, START))["digest"],
        "guard": read(cap.parent.marker(cut))["digest"],
        "short": read(data.DEST)["digest"],
        "long": read(cap.long.DEST)["digest"],
        "ridge": factors.solver.RIDGE,
    }


def checked(cut, file=None):
    doc = prior.fitted.local.STORE.load(file or marker(cut), config(cut))
    base = head(cut, BASE).read_bytes()
    if (
        set(doc["files"]) != set(EDITS)
        or set(doc["held"]) != set(ORDER[:-1])
        or len({s for s, _ in doc["files"].values()}) != len(EDITS)
        or not 0 <= doc["error"] < 1.0e-5
    ):
        raise ValueError("Incomplete matched fit")
    for a, (sha, drift) in doc["files"].items():
        p = head(cut, a)
        raw = p.read_bytes()
        if (
            raw == base
            or len(raw) != len(base)
            or raw[: -32 * W] != base[: -32 * W]
            or sha != checksum(p)
            or not 0 <= drift < 1.0e-4
        ):
            raise ValueError("Unexpected stored correction")
    for by_kind in doc["held"].values():
        if set(by_kind) != {"total", *data.panel.FAMILIES}:
            raise ValueError("Missing task")
        for kind, numbers in by_kind.items():
            scale = 1 if kind == "total" else 4
            if len(numbers) != len(SIZES) or any(
                type(x) != int or not 0 <= x <= limit // scale
                for x, limit in zip(numbers, SIZES, strict=True)
            ):
                raise ValueError("Invalid group counts")
        if [
            sum(by_kind[k][i] for k in data.panel.FAMILIES) for i in range(len(SIZES))
        ] != by_kind["total"]:
            raise ValueError("Nonadditive totals")
    return doc


def load(cut):
    import numpy as np

    prior.fitted.checked(cut)
    path = cap.stage(cut).checked()
    raw = (
        np.fromfile(path, dtype="<f4", count=cap.N * (W + 12))
        .reshape(cap.N, -1)
        .astype(float)
    )
    x, u, g, prod = np.split(raw, [W, W + 4, W + 8], axis=1)
    if not np.isfinite(raw).all() or not np.allclose(
        prod, g * np.exp(-np.logaddexp(0.0, -g)) * u, rtol=2e-4, atol=2e-4
    ):
        raise ValueError("Changed block inputs")
    guard = prior.fitted.load(cut)[2]
    h = np.column_stack([g, u])
    w = (
        np.frombuffer(head(cut, BASE).read_bytes()[-32 * W :], dtype="<f4")
        .reshape(8, W)
        .T.astype(float)
    )
    return x, h, w, guard


def observations(cut):
    qs = data.questions()
    index = data.pairs(qs)
    keys = sorted(index, key=index.get)
    z = prior.engine(cut).experiment().stage(prior.CROSS)
    z.checked(prior.CROSS, prior.RESET)
    old, trace, *_ = z.checked(prior.CROSS, START)
    direct = data.reference().checked()["rows"]
    slow = cap.long.stage().checked(cap.long.EXAM)["rows"]
    expected = [r.uid for r in cap.long.requests(qs, direct)]
    if expected != [r[0] for r in slow]:
        raise ValueError("Inconsistent teacher order")

    def votes(rows):
        return factors.average(
            keys,
            [
                response(q, s) if done else 0
                for q, (_, s, _, done, *_) in zip(qs, rows, strict=True)
            ],
        )

    replies = scores.prev.direct.score.bridge.decode(qs, old)
    return qs, keys, [votes(slow), votes(direct), votes(replies)], trace


def diagnostic(qs, keys, h):
    before, changed = factors.interrogate(keys, h)
    _, _, exchange, _ = factors.layout(keys)
    old = gate.signs(qs, before)
    swap = gate.signs(qs, changed)
    hits = scores.measure(
        qs, [[q.uid, s, 1, True, None] for q, s in zip(qs, old, strict=True)]
    )[0]
    out = {}
    for k in data.panel.FAMILIES:
        counts = [sum(key[0] == k for key in hits[u]) for u in UNITS]
        pairs = [(i, j) for i, j in enumerate(exchange) if i < j and qs[i].kind == k]
        for same in (False, True):
            subset = [
                (i, j) for i, j in pairs if (qs[i].answer == qs[j].answer) == same
            ]
            if len(subset) != 96:
                raise ValueError("Unbalanced query swap")
            correct = [
                (i, j)
                for i, j in subset
                if old[i] == qs[i].answer and old[j] == qs[j].answer
            ]
            followed = sum(
                swap[i] == qs[j].answer and swap[j] == qs[i].answer for i, j in correct
            )
            counts.extend([len(correct), int(followed)])
        out[k] = counts
    out["total"] = [sum(v) for v in zip(*out.values(), strict=True)]
    return out


def run(cut):
    if marker(cut).exists():
        return checked(cut)
    import numpy as np

    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(cut)
    x, h, w, guard = load(cut)
    qs, keys, estimates, trace = observations(cut)
    error = float(
        np.max(np.abs(factors.solver.signal_and_jacobian(h + x @ w)[0] - trace))
    )
    if not math.isfinite(error) or error >= 1.0e-5:
        raise ValueError("Stored states do not explain original comparison")
    held, weights = factors.study(x, guard, h, w, keys, estimates)
    doc = {"files": {}, "held": {}, "error": error}
    for a, m in weights.items():
        path = head(cut, a)
        path.write_bytes(head(cut, BASE).read_bytes()[: -32 * W] + m.T.tobytes())
        restored = np.frombuffer(path.read_bytes()[-32 * W :], "<f4").reshape(8, W).T
        if not np.array_equal(restored, m):
            raise ValueError("Stored rows changed")
        doc["files"][a] = [
            checksum(path),
            float(np.max(np.abs(guard @ (restored - w)))),
        ]
    for a, coords in held.items():
        doc["held"][a] = diagnostic(qs, keys, coords)
        print("Held", cut, a, doc["held"][a]["total"], flush=True)
    if config(cut) != cfg:
        raise ValueError("Changed calibration source")
    prior.fitted.local.STORE.save(marker(cut), cfg, doc, lambda p: checked(cut, p))


def job(cut):
    from campaign import Work

    return Work(
        "twin-fit-" + cut,
        marker(cut),
        ("flock", ".local/twin-fit.lock", "./run-block-cut", "--twin-fit", cut),
        (
            cap.marker(cut),
            prior.marker(prior.CROSS, cut, START),
            prior.fitted.marker(cut),
        ),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (name,) = sys.argv[1:]
        run(name)
