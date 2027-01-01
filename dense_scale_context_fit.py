"""Modify only the twelve new input directions in the exported Copy file."""

import math
import sys
from pathlib import Path

import dense_scale_context_solve as solver
from binding_portable import checksum
from width_study import read

src = solver.src
d = src.d
b, c, f, j = d.b, d.c, d.f, d.j
SCRIPT = Path(__file__)
ROOT = src.ROOT / "files"
READY = ROOT / "training.json"
HELD = ROOT / "held.json"
ZERO, COPY = d.ZERO, d.s.COPY
QUIET, FLIP, SCALE, QUESTION = "evidence", "mirror", "scalar", "question"
EDITS = (QUIET, FLIP, SCALE, QUESTION)
ARMS = (ZERO, COPY, *EDITS)
ON = (COPY, *EDITS)


def files(m):
    if m in (ZERO, COPY):
        return d.files(m)
    if m not in EDITS:
        raise ValueError("Unknown context edit")
    return d.files(COPY)[0], ROOT / (m + ".lora.gguf")


def config():
    return {
        "script": checksum(SCRIPT),
        "solver": checksum(solver.SCRIPT),
        "features": read(src.READY)["digest"],
        "original": read(d.READY)["digest"],
        "prior": checksum(d.SCRIPT),
        "metric": checksum(d.s.SCRIPT),
        "writer": checksum(Path(b.a.__file__)),
    }


def deployment(m):
    if m in (c.BASE, c.RESET):
        return d.tr.trial.d.deployment(m)
    if m in (COPY, ZERO):
        return d.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def matrices(gg, m):
    book = gg.GGUFReader(str(files(m)[1]))
    if book.fields["adapter.lora.alpha"].contents() != b.a.ALPHA:
        raise ValueError("Changed adapter scaling")
    return {x.name: x.data for x in book.tensors}


def modify(base, left):
    import numpy as np

    a = base[b.A].copy()
    size = d.s.RANK + 4
    if a.shape != (size, left.shape[0]) or left.shape[1] != d.s.RANK:
        raise ValueError("Changed adapter width")
    a[4:] = (left.T * (size / b.a.ALPHA)).astype("<f2")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite stored correction")
    return {**base, b.A: a}


def confirm(base, edited):
    import numpy as np

    if (
        base.keys() != edited.keys()
        or any(not np.array_equal(edited[k], v) for k, v in base.items() if k != b.A)
        or not np.array_equal(edited[b.A][:4], base[b.A][:4])
    ):
        raise ValueError("Unexpected weight change")
    return d.weights(edited)[0]


def feature_sets():
    import numpy as np

    hidden, guard, u, v, idx = d.measured("train")
    protected = hidden.reshape(-1, hidden.shape[-1])
    return (
        np.vstack((protected, guard.reshape(-1, hidden.shape[-1]))),
        hidden,
        u,
        v,
        idx,
    )


def measure(locked, weights, ref, right):
    import numpy as np

    def energy(y):
        values = locked @ y
        return float(np.sum(values * (values @ (right @ right.T))))

    baseline = energy(ref)
    if not baseline > 0:
        raise ValueError("Zero constrained energy")
    return energy(weights - ref) / baseline


def design(lengths, locked, base):
    import numpy as np

    fitted, summary = {}, {}
    left, right = d.weights(base)
    basis, unique = solver.span(locked)
    print("Constrained input span", unique, basis.shape, flush=True)
    for m, start, stop in ((QUIET, src.TRAIN, src.HOLD), (QUESTION, 0, src.TRAIN)):
        gram = solver.second_moment(solver.rows(lengths, start, stop), len(left))
        target, summary[m] = solver.solve(gram, basis, left, right)
        fitted[m] = target
        if m == QUIET:
            fitted[FLIP] = 2 * left - target
            stored = confirm(base, modify(base, target))
            factor = (
                solver.cost(gram, stored, right) / solver.cost(gram, left, right)
            ) ** 0.5
            fitted[SCALE] = factor * left
        print("Verified constrained solve", m, summary[m], flush=True)
        del gram
    if not 0 < factor < 1 or any(
        np.max(np.abs(locked @ (v - left))) > 1e-8
        for m, v in fitted.items()
        if m != SCALE
    ):
        raise ValueError("Constraint or matched scalar failed")
    return fitted, summary, [len(locked), unique, basis.shape[1]], factor


def energies(lengths, start, stop, writes, right):
    totals = solver.projected_energy(solver.rows(lengths, start, stop), writes, right)
    return {k: v / totals[COPY] for k, v in totals.items()}


def fit():
    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    lengths = src.checked(verify_data=True)["sizes"]
    old = d.checked(verify=True)["refs"][COPY]
    gg = bit_tensors.library()
    base = matrices(gg, COPY)
    left, right = d.weights(base)
    locked, hidden, u, v, idx = feature_sets()
    updates, solves, span, scalar = design(lengths, locked, base)
    writes = {COPY: left}
    refs, drift = {}, {}
    for m in EDITS:
        path = files(m)[1]
        b.a.write(gg, path, modify(base, updates[m]))
        writes[m] = confirm(base, matrices(gg, m))
        drift[m] = [measure(locked, y, left, right) for y in (updates[m], writes[m])]
        refs[m] = {**old, "adapter": checksum(path)}
    metrics = {m: d.s.audit(hidden, idx, u, v, (writes[m], right), COPY) for m in ON}
    train = energies(lengths, src.TRAIN, src.HOLD, writes, right)
    question = energies(lengths, 0, src.TRAIN, writes, right)
    d.checked(verify=True)
    doc = {
        "refs": refs,
        "drift": drift,
        "span": span,
        "scalar": scalar,
        "solutions": solves,
        "evidence": train,
        "questions": question,
        "metrics": metrics,
    }
    j.c.save(READY, cfg, doc, lambda file: checked(file, verify=True))
    print("Stored context updates", train, question, flush=True)


def validate_metrics(vals, n=6):
    if set(vals) != set(ON) or any(
        len(row) != n or not all(math.isfinite(x) and x >= 0 for x in row)
        for row in vals.values()
    ):
        raise ValueError("Bad perturbation audit")


def validate_energy(values):
    if (
        set(values) != set(ON)
        or values[COPY] != 1
        or any(not math.isfinite(x) or x < 0 for x in values.values())
    ):
        raise ValueError("Invalid relative activity")


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    ref = d.checked()["refs"][COPY]
    if set(doc["refs"]) != set(EDITS) or len(
        {ref["adapter"], *(v["adapter"] for v in doc["refs"].values())}
    ) != len(ON):
        raise ValueError("Missing context controls")
    for m, info in doc["refs"].items():
        if {**info, "adapter": ref["adapter"]} != ref or sum(
            path.stat().st_size for path in files(m)
        ) != ref["bytes"]:
            raise ValueError("Changed base or deployment cost")
        if verify:
            d.tr.r.t.a.verify(info, files(m))
    n, unique, rank = doc["span"]
    if n != 4 * src.HOLD or not 0 < rank <= unique <= n or not 0 < doc["scalar"] < 1:
        raise ValueError("Unexpected constraint count or scalar")
    if set(doc["solutions"]) != {QUIET, QUESTION} or set(doc["drift"]) != set(EDITS):
        raise ValueError("Missing solve")
    for lam, it, error, ratio, obj in doc["solutions"].values():
        if not (
            0 < lam < math.inf
            and 1 <= it <= 16
            and 0 <= error < 1.0e-9
            and 0 <= ratio <= obj <= 1 + 1.0e-9
        ):
            raise ValueError("Failed optimum")
    for m, (before, after) in doc["drift"].items():
        if (
            not 0 <= before < math.inf
            or not 0 <= after < math.inf
            or m != SCALE
            and before > 1.0e-10
        ):
            raise ValueError("Bad stored constraint check")
    validate_metrics(doc["metrics"])
    validate_energy(doc["questions"])
    v = doc["evidence"]
    validate_energy(v)
    if not 0 < v[QUIET] < 1 < v[FLIP] or not math.isclose(
        v[QUIET], v[SCALE], rel_tol=0.005
    ):
        raise ValueError("Unmatched energy controls")
    return doc


def held_config():
    return {
        "driver": checksum(SCRIPT),
        "weights": read(READY)["digest"],
        "solver": checksum(solver.SCRIPT),
    }


def tested(file=HELD):
    data = j.c.load(file, held_config())
    validate_energy(data["evidence"])
    if set(data["metrics"]) != set(d.p.PANELS):
        raise ValueError("Missing transfer diagnostic")
    for metrics in data["metrics"].values():
        validate_metrics(metrics)
    return data


def test():
    import bit_tensors

    if HELD.is_file():
        return tested()
    checked(verify=True)
    lengths = src.checked(verify_data=True)["sizes"]
    gg = bit_tensors.library()
    base = matrices(gg, COPY)
    _, right = d.weights(base)
    writes = {m: confirm(base, matrices(gg, m)) for m in ON}
    activity = energies(lengths, src.HOLD, src.TOTAL, writes, right)
    out = {}
    prior = d.tested()
    for name in d.p.PANELS:
        x, _, u, v, idx = d.measured(name)
        out[name] = {
            m: d.s.audit(x, idx, u, v, (weights, right), COPY)
            for m, weights in writes.items()
        }
        if any(
            not math.isclose(a, b0, rel_tol=1.0e-8, abs_tol=1.0e-10)
            for a, b0 in zip(out[name][COPY], prior[name][COPY], strict=True)
        ):
            raise ValueError("Changed Copy audit")
    j.c.save(HELD, held_config(), {"evidence": activity, "metrics": out}, tested)
    print("Held context activity", activity, flush=True)


def jobs():
    from campaign import Work

    args = ("flock", ".local/budget-gram.lock", "./run-block-cut", "--context-fit")
    yield Work("context-down-write", READY, (*args, "fit"), (src.READY, d.HELD))
    yield Work("context-down-held", HELD, (*args, "held"), (READY,))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"fit": fit, "held": test}[sys.argv[1]]()
