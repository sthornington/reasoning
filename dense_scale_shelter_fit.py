"""Retain Guide at proposal positions while suppressing its response to evidence histories."""

import math
from pathlib import Path

import dense_scale_verdict_fit as old
from binding_portable import checksum
from width_study import read

d, w, p, j, v, c, b = old.d, old.w, old.p, old.j, old.v, old.c, old.b
h = old.context
solver, src = h.solver, h.src
SCRIPT = Path(__file__)
ROOT = v.ROOT / "shelter"
READY = ROOT / "stored.json"
GUIDE, ZERO, RELOAD = old.TEACH, old.ZERO, old.RELOAD
SAFE, QUESTION, REVERSE = "evidence", "question", "mirror"
EDITS = (SAFE, QUESTION, REVERSE)
FILES = (GUIDE, *EDITS)
GROUPS = {
    SAFE: (src.TRAIN, src.HOLD),
    QUESTION: (0, src.TRAIN),
    "held": (src.HOLD, src.TOTAL),
}


def files(m):
    if m in (ZERO, GUIDE, RELOAD):
        return old.files(m)
    if m not in EDITS:
        raise ValueError("Unknown edit")
    return old.files(GUIDE)[0], ROOT / (m + ".lora.gguf")


def deployment(m):
    if m in (ZERO, GUIDE, RELOAD):
        return old.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def config():
    return {
        "driver": checksum(SCRIPT),
        "source": read(old.READY)["digest"],
        "histories": read(src.READY)["digest"],
        "basis": checksum(h.SCRIPT),
        "solver": checksum(solver.SCRIPT),
        "training": read(p.marker(p.TRAIN))["digest"],
        "proposal": read(p.marker(p.TEST))["digest"],
        "original": checksum(old.SCRIPT),
        "writer": checksum(Path(b.a.__file__)),
    }


def features(name):
    import numpy as np

    p.checked(name, verify=True)
    width = d.h.width(d.SOURCE)
    data = np.memmap(
        p.marker(name).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(len(v.sample(name)), 4, p.STRIDE // 4),
    )
    return data[:, 0, : 4 * width].reshape(-1, 4, width).astype(float)


def active(gg, m):
    import numpy as np

    reader = gg.GGUFReader(str(files(m)[1]))
    if reader.fields["adapter.lora.alpha"].contents() != b.a.ALPHA:
        raise ValueError("Scale changed")
    tensors = {x.name: x.data for x in reader.tensors}
    left, right = d.weights(tensors)
    if (
        np.any(left[:, 4:])
        or np.any(right[4:])
        or np.linalg.matrix_rank(right[:4]) != 4
    ):
        raise ValueError("Expected four active directions")
    return tensors, left[:, :4], right[:4]


def solve(gram, u, left, right):
    import numpy as np

    # The same invertible output Gram multiplies both terms of the
    # projected normal equation on the right, and therefore cancels.
    if np.linalg.matrix_rank(right) != len(right):
        raise ValueError("Rank deficient outputs")
    solution, info = solver.solve(gram, u, left, np.eye(len(right)))
    delta = solution - left
    scale = info[0]
    grad = (gram @ solution + scale * delta) @ (right @ right.T)
    gradient = grad - u @ (u.T @ grad)
    norm = np.linalg.norm((gram @ left) @ (right @ right.T))
    err = float(np.linalg.norm(gradient) / norm)
    base = solver.cost(gram, left, right)
    response = solver.cost(gram, solution, right) / base
    objective = response + scale * float(np.sum((delta @ right) ** 2)) / base
    if not (0 <= err < 1e-8 and 0 <= response <= objective < 1.0000001):
        raise ValueError("Unverified optimum")
    return solution, [scale, err, response, objective]


def export(gg, base, desired, right):
    import numpy as np

    refs = {}
    ref = old.deployment(GUIDE)[1]
    for m in EDITS:
        update = np.zeros((len(desired[m]), 12))
        update[:, :4] = desired[m]
        mats = h.modify(base, update)
        b.a.write(gg, files(m)[1], mats)
        refs[m] = {**ref, "adapter": checksum(files(m)[1])}
    actual = {}
    for m in FILES:
        mats, a, z = active(gg, m)
        h.confirm(base, mats)
        if not np.array_equal(z, right):
            raise ValueError("Changed output vectors")
        actual[m] = a
    return actual, refs


def measurement(weights, right, x):
    import numpy as np

    baseline = x @ weights[GUIDE] @ right
    return {
        m: [old.ratio(v, baseline), old.ratio(v - baseline, baseline)]
        for m, a in weights.items()
        for v in [(x @ a) @ right]
        if np.isfinite(v).all()
    }


def gate(doc):
    held = doc["response"]["held"]
    return held[SAFE] < min(0.5, held[QUESTION]) and doc["train"][SAFE][1] < 0.001


def checked(file=READY, verify=False):
    out = j.c.load(file, config())
    ref = old.deployment(GUIDE)[1]
    if (
        set(out["refs"]) != set(EDITS)
        or len({ref["adapter"], *(x["adapter"] for x in out["refs"].values())}) != 4
    ):
        raise ValueError("Repeated deployment")
    for m, r in out["refs"].items():
        if {**r, "adapter": ref["adapter"]} != ref or sum(
            x.stat().st_size for x in files(m)
        ) != ref["bytes"]:
            raise ValueError("Size changed")
        if verify:
            d.tr.r.t.a.verify(r, files(m))
    if set(out["response"]) != set(GROUPS):
        raise ValueError("Missing history group")
    for test in out["response"].values():
        if (
            set(test) != set(FILES)
            or not math.isclose(test[GUIDE], 1)
            or not all(0 < x < math.inf for x in test.values())
        ):
            raise ValueError("Invalid history response")
    for k in ("train", "test"):
        group = out[k]
        if (
            set(group) != set(FILES)
            or group[GUIDE] != [1.0, 0.0]
            or not all(0 <= z < math.inf for rec in group.values() for z in rec)
        ):
            raise ValueError("Missing proposal check")
    if not all(0 <= x < 1e-3 for x in out["locked"].values()):
        raise ValueError("Drift on locked rows")
    return out


def run():
    import numpy as np

    import bit_tensors

    if READY.is_file():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    old.checked(verify=True)
    gg = bit_tensors.library()
    base, left, right = active(gg, GUIDE)
    lengths = src.checked(verify_data=True)["sizes"]
    training = features(p.TRAIN)
    locks = np.vstack([h.feature_sets()[0], training.reshape(-1, len(left))])
    u, count = solver.span(locks)
    print("Locked subspace", count, u.shape, flush=True)
    desired, details = {}, {}
    for m in (SAFE, QUESTION):
        gram = solver.second_moment(solver.rows(lengths, *GROUPS[m]), len(left))
        desired[m], details[m] = solve(gram, u, left, right)
        print("Verified solution", m, details[m], flush=True)
        del gram
    desired[REVERSE] = 2 * left - desired[SAFE]
    actual, refs = export(gg, base, desired, right)
    locked = {
        m: old.ratio((locks @ (a - left)) @ right, (locks @ left) @ right)
        for m, a in actual.items()
    }
    training = measurement(actual, right, training[:, -1])
    response = {}
    for m, bounds in GROUPS.items():
        energies = solver.projected_energy(solver.rows(lengths, *bounds), actual, right)
        response[m] = {k: x / energies[GUIDE] for k, x in energies.items()}
    test = measurement(actual, right, features(p.TEST)[:, -1])
    out = {
        "refs": refs,
        "locked": locked,
        "response": response,
        "solve": details,
        "rank": int(u.shape[1]),
        "train": training,
        "test": test,
    }
    j.c.save(READY, cfg, out, lambda file: checked(file, True))
    print(
        "Held response",
        response["held"],
        "proposal",
        test,
        "gate",
        gate(out),
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "shelter-fit",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--shelter-fit"),
        (old.READY, src.READY, p.marker(p.TEST)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
