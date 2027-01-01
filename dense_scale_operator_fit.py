"""Project out the signed edit at matched comparative tokens in layer 22."""

import math
from pathlib import Path

import dense_scale_context_fit as h
from binding_portable import checksum
from width_study import read

src, d, j, c, f = h.src, h.d, h.j, h.c, h.f
SCRIPT = Path(__file__)
ROOT = d.ROOT / "operator"
READY = ROOT / "files.json"
ZERO, COPY = h.ZERO, h.COPY
LESS, MORE, NEXT, MIRROR = "less", "atleast", "next", "mirror"
EDITS = (LESS, MORE, NEXT, MIRROR)
ARMS = (ZERO, COPY, *EDITS)
TARGETS = (LESS, MORE, NEXT)
SITES = (*TARGETS, "near", "open", "answer")


def files(m):
    if m in (ZERO, COPY):
        return d.files(m)
    if m not in EDITS:
        raise ValueError("Unexpected edit")
    return d.files(COPY)[0], ROOT / (m + ".lora.gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "prior": checksum(h.SCRIPT),
        "features": read(src.READY)["digest"],
        "fit": read(d.READY)["digest"],
        "projector": checksum(h.solver.SCRIPT),
        "weights": checksum(d.SCRIPT),
        "writer": checksum(Path(h.b.a.__file__)),
    }


def positions(a, b):
    if len(a) != len(b) or a[-4:] != [34, 35, 6566, 1058] or b[-4:] != a[-4:]:
        raise ValueError("Unmatched comparison")
    diff = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    if len(diff) != 2 or diff[1] != diff[0] + 1 or diff[1] + 2 >= len(a) - 4:
        raise ValueError("Expected two adjacent changed tokens")
    return diff


def extract(qs, ids, select, path, offsets):
    import numpy as np

    width = src.h.width(src.SOURCE)
    out = {m: [] for m in SITES}
    phrases = set()
    with path.open("rb") as stream:

        def inputs(i):
            stream.seek(offsets[i])
            x = np.fromfile(stream, dtype="<f4", count=len(ids[i]) * width).reshape(
                -1, width
            )
            if x.shape != (len(ids[i]), width) or not np.isfinite(x).all():
                raise ValueError("Invalid activation")
            return x

        for a, b, x, y in d.p.groups(qs):
            if qs[a].kind not in select:
                continue
            for i, k in ((a, b), (x, y)):
                pos = positions(ids[i], ids[k])
                phrases.add(tuple(ids[jj][ii] for jj in (i, k) for ii in pos))
                low, high = inputs(i), inputs(k)
                if not np.array_equal(low[: pos[0]], high[: pos[0]]):
                    raise ValueError("Comparison changed an earlier input")
                later = [u + 2 for u in pos]
                for name, values in (
                    (LESS, low[pos]),
                    (MORE, high[pos]),
                    (NEXT, low[later]),
                    ("near", high[later]),
                    ("open", low[[-4]]),
                    ("answer", low[[-1]]),
                ):
                    out[name].append(values)
    if len(phrases) != 1 or not out[LESS]:
        raise ValueError("Unexpected instruction vocabulary")
    return {m: np.vstack(v).astype(float) for m, v in out.items()}, list(phrases.pop())


def unique_unit(rows):
    import numpy as np

    if rows.ndim != 2 or not len(rows) or not np.isfinite(rows).all():
        raise ValueError("Invalid response rows")
    ix = list({v.tobytes(): i for i, v in enumerate(rows)}.values())
    a = rows[ix].astype(float)
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    if not np.all(norm > 0):
        raise ValueError("Empty input")
    return a / norm


def update(left, target, basis):
    import numpy as np

    x = unique_unit(target)
    if len(left) != x.shape[1] or len(basis) != len(left):
        raise ValueError("Inconsistent width")

    def remove(a):
        return a - (a @ basis) @ basis.T

    design = remove(x)
    gram = design @ design.T
    ridge = float(np.trace(gram)) / (64 * len(x))
    if not ridge > 1e-14:
        raise ValueError("No free comparison direction")
    residual = x @ left
    delta = -design.T @ np.linalg.solve(gram + ridge * np.eye(len(x)), residual)
    delta = remove(delta.T).T
    gradient = design.T @ (x @ (left + delta)) + ridge * delta
    denominator = np.linalg.norm(design.T @ residual)
    if not denominator > 0:
        raise ValueError("Zero response")
    relative = float(np.linalg.norm(gradient) / denominator)
    if (
        relative > 1e-8
        or not np.isfinite(delta).all()
        or np.linalg.norm(x @ (left + delta)) >= np.linalg.norm(residual)
    ):
        raise ValueError("Unverified constrained minimum")
    return delta, [
        len(x),
        ridge,
        relative,
        float(np.linalg.norm(delta) / np.linalg.norm(left)),
    ]


def metrics(states, weights, right):
    import numpy as np

    out = {}
    for key, x in states.items():
        y = x @ weights[COPY]
        g = right @ right.T

        def energy(z, g=g):
            return float(np.sum((z @ g) * z))

        base = energy(y)
        if not 0 < base < math.inf:
            raise ValueError("No measurable response")
        out[key] = {}
        for m, w in weights.items():
            res = x @ w
            out[key][m] = [energy(res) / base, energy(res - y) / base]
    return out


def validate(values):
    if set(values) != set(SITES):
        raise ValueError("Missing positions")
    for row in values.values():
        if (
            set(row) != {COPY, *EDITS}
            or row[COPY] != [1.0, 0.0]
            or any(
                len(v) != 2 or any(not 0 <= t < math.inf for t in v)
                for v in row.values()
            )
        ):
            raise ValueError("Invalid response energy")


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    validate(doc["metrics"])
    old = d.checked()["refs"][COPY]
    if (
        set(doc["refs"]) != set(EDITS)
        or len({old["adapter"], *(v["adapter"] for v in doc["refs"].values())})
        != len(EDITS) + 1
    ):
        raise ValueError("Repeated files")
    for m, ref in doc["refs"].items():
        if {**ref, "adapter": old["adapter"]} != old or sum(
            p.stat().st_size for p in files(m)
        ) != ref["bytes"]:
            raise ValueError("Deployment changed")
        if verify:
            d.tr.r.t.a.verify(ref, files(m))
        before, after = doc["drift"][m]
        if not (0 <= before < 1e-12 and 0 <= after < 1e-3):
            raise ValueError("Lost protected response")
    if set(doc["solutions"]) != set(TARGETS) or len(doc["phrases"]) != 4:
        raise ValueError("Incomplete solves")
    return doc


def deployment(m):
    if m in (COPY, ZERO):
        return d.deployment(m)
    if m in (c.BASE, c.RESET):
        return h.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def matrices(gg, m):
    reader = gg.GGUFReader(str(files(m)[1]))
    if reader.fields["adapter.lora.alpha"].contents() != h.b.a.ALPHA:
        raise ValueError("Wrong scale")
    return {x.name: x.data for x in reader.tensors}


def read_weights(gg):
    base = matrices(gg, COPY)
    left, right = d.weights(base)
    return {COPY: left, **{m: h.confirm(base, matrices(gg, m)) for m in EDITS}}, right


def run():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    old = d.checked(verify=True)["refs"][COPY]
    gg = bit_tensors.library()
    base = matrices(gg, COPY)
    left, right = d.weights(base)
    lengths = src.checked(verify_data=True)["sizes"]
    qs = d.tr.questions("train")
    states, phrases = extract(
        qs,
        src.prompts()[: len(qs)],
        {"load", "total"},
        src.READY.with_suffix(".bin"),
        src.offsets(lengths, len(left)),
    )
    locked = h.feature_sets()[0]
    updates, solutions, protected = {}, {}, {}
    for targets, other in (((LESS, NEXT), MORE), ((MORE,), LESS)):
        guards = np.vstack([locked, states[other]])
        basis, _ = h.solver.span(guards)
        for m in targets:
            delta, solutions[m] = update(left, states[m], basis)
            updates[m] = left + delta
            protected[m] = guards
            if m == LESS:
                updates[MIRROR] = left - delta
                protected[MIRROR] = guards
            print("Constrained update", m, solutions[m], flush=True)
    refs = {}
    for m in EDITS:
        path = files(m)[1]
        h.b.a.write(gg, path, h.modify(base, updates[m]))
        refs[m] = {**old, "adapter": checksum(path)}
    weights, right = read_weights(gg)
    drift = {
        m: [h.measure(protected[m], x, left, right) for x in (updates[m], weights[m])]
        for m in EDITS
    }
    results = metrics(states, weights, right)
    print("Reloaded", drift, results[LESS], flush=True)
    j.c.save(
        READY,
        cfg,
        {
            "metrics": results,
            "drift": drift,
            "solutions": solutions,
            "phrases": phrases,
            "refs": refs,
        },
        lambda file: checked(file, True),
    )


def job():
    from campaign import Work

    return Work(
        "operator-fit",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--operator-fit"),
        (d.READY, src.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
