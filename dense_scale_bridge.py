"""Write a low-rank predictor of the missing residual at the input to the intact tail."""

import math
from pathlib import Path

import dense_scale_bridge_capture as x
from binding_portable import checksum
from width_study import read

d, j, c = x.d, x.j, x.c
a = d.a
SCRIPT = Path(__file__)
ROOT = x.ROOT / "write"
READY = ROOT / "edits.json"
NULL, PLAIN, PROTECT, WRONG = "null", "plain", "protect", "opposite"
ARMS = (NULL, PLAIN, PROTECT, WRONG)
RANK = 28
RIDGE = 0.01
NAME = f"blk.{x.K}.ffn_down.weight"
A, B = NAME + a.A, NAME + a.B
EXTRA = RANK * (x.width(x.FIT) + x.f.W)


def config():
    return {
        "driver": checksum(SCRIPT),
        "source": read(d.READY)["digest"],
        "captures": {m: read(x.marker(m))["digest"] for m in x.ORDER},
        "rank": RANK,
        "penalty": RIDGE,
    }


def files(m):
    if m not in ARMS:
        raise ValueError("Unknown write")
    return d.files(x.FIT)[0], ROOT / (m + ".lora.gguf")


def samples(m):
    import numpy as np

    w = x.width(m)
    v = np.memmap(
        x.marker(m).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(x.N + len(x.DUP), x.stride(m) // 4),
    )[: x.N]
    state = v[:, 4 * w : 4 * w + x.f.W].astype(float)
    hidden = v[:, : 4 * w].reshape(x.N, 4, w)
    if not np.isfinite(state).all() or not np.isfinite(hidden).all():
        raise ValueError("Invalid tap")
    return hidden, state


def features(hidden):
    import numpy as np

    lengths = np.linalg.norm(hidden.astype(float), axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths <= 0).any():
        raise ValueError("Cannot normalize inputs")
    states = hidden / lengths
    return states[:, -1], states[:, :-1].reshape(-1, states.shape[-1]), lengths[:, -1]


def learn(inputs, guards, targets):
    import numpy as np

    n = len(inputs)
    full = np.vstack([inputs, guards])
    gram = full @ full.T
    gram.flat[:: len(gram) + 1] += RIDGE
    out = np.zeros((len(gram), targets.shape[1]))
    out[:n] = targets
    return full.T @ np.linalg.solve(gram, out)


def predict(hidden, start, goal, pairs):
    import numpy as np

    if sorted(pairs) != list(range(len(start))) or any(
        pairs[k] != i or k == i for i, k in enumerate(pairs)
    ):
        raise ValueError("Expected paired targets")
    x0, early, norm = features(hidden)
    desired = goal - start
    basis = np.linalg.svd(desired, full_matrices=False)[2][:RANK]
    target = (desired @ basis.T) / norm
    switched = ((goal[pairs] - start) @ basis.T) / norm
    direct = learn(x0, early[:0], target)
    protected = learn(x0, early, np.hstack((target, switched)))
    weights = {
        NULL: np.zeros_like(direct),
        PLAIN: direct,
        PROTECT: protected[:, :RANK],
        WRONG: protected[:, RANK:],
    }
    if basis.shape != (RANK, start.shape[1]) or not all(
        np.isfinite(w).all() for w in weights.values()
    ):
        raise ValueError("Wrong fitted shape")
    return basis, weights


def expand(weights, projection, basis):
    import numpy as np

    l, r = weights[A], weights[B]
    rank = 4 + RANK
    alpha = a.ALPHA
    if (
        l.shape != (4, projection.shape[0])
        or r.shape != (basis.shape[1], 4)
        or projection.shape[1] != len(basis)
        or len(basis) != RANK
        or alpha != 2
    ):
        raise ValueError("Wrong factors")
    updated = weights.copy()
    updated[A] = np.vstack([l, projection.T * (rank / alpha)]).astype("<f2")
    updated[B] = np.hstack([r.astype(float) * (rank / 4), basis.T]).astype("<f2")
    if (
        not np.array_equal(updated[B][:, :4].astype(float) * 4 / rank, r)
        or not np.array_equal(l, updated[A][:4])
        or not np.isfinite(updated[A]).all()
        or not np.isfinite(updated[B]).all()
    ):
        raise ValueError("Changed old rank")
    return updated


def diagnostic(saved, hidden, start, goal):
    import numpy as np

    left = saved[A][4:].astype(float).T
    right = saved[B][:, 4:].astype(float).T
    delta = (hidden.astype(float) @ left) @ right * (a.ALPHA / (4 + RANK))
    error = goal - start
    denominator = np.sum(error**2)
    return [
        float(np.sum((error - delta[:, -1]) ** 2) / denominator),
        *[float(np.sum(delta[:, i] ** 2) / denominator) for i in range(4)],
    ]


def checked(file=READY, verify=False):
    data = j.c.load(file, config())
    old = d.checked()["refs"][x.FIT]
    refs = data["refs"]
    if set(refs) != set(ARMS) or len({v["adapter"] for v in refs.values()}) != len(
        ARMS
    ):
        raise ValueError("Missing edits")
    for m, ref in refs.items():
        if (
            ref["parameters"] != old["parameters"] + EXTRA
            or ref["bytes"] != old["bytes"] + 2 * EXTRA
            or ref["model"] != old["model"]
            or sum(p.stat().st_size for p in files(m)) != ref["bytes"]
        ):
            raise ValueError("Different deployment budget")
        vals = data["effects"][m]
        if len(vals) != 5 or any(not math.isfinite(v) or v < 0 for v in vals):
            raise ValueError("Bad local reconstruction")
        if verify:
            d.r.t.a.verify(ref, files(m))
    if data["effects"][NULL] != [1.0, 0.0, 0.0, 0.0, 0.0]:
        raise ValueError("Active null")
    return data


def deployment(m):
    if m in (c.BASE, c.RESET):
        return d.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def run():
    import bit_tensors

    if READY.is_file():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    for m in x.ORDER:
        x.checked(m, verify=True)
    hidden, start = samples(x.FIT)
    _, goal = samples(x.PARENT)
    basis, updates = predict(hidden, start, goal, x.pairings())
    gg = bit_tensors.library()
    _, ref, paths = x.deployment(x.FIT)
    d.r.t.a.verify(ref, paths)
    reader = gg.GGUFReader(str(paths[1]))
    if reader.fields["adapter.lora.alpha"].contents() != a.ALPHA:
        raise ValueError("Different source scale")
    old = {t.name: t.data for t in reader.tensors}
    refs, effects = {}, {}
    for m in ARMS:
        mats = expand(old, updates[m], basis)
        adapter = files(m)[1]
        a.write(gg, adapter, mats)
        out = gg.GGUFReader(str(adapter))
        saved = {t.name: t.data for t in out.tensors}
        if (
            sum(t.size for t in saved.values()) - sum(t.size for t in old.values())
            != EXTRA
        ):
            raise ValueError("Wrong parameter count")
        effects[m] = diagnostic(saved, hidden, start, goal)
        refs[m] = {
            **ref,
            "parameters": ref["parameters"] + EXTRA,
            "bytes": sum(p.stat().st_size for p in files(m)),
            "adapter": checksum(adapter),
        }
        print(
            "Verified residual write",
            m,
            refs[m]["bytes"],
            [round(v, 5) for v in effects[m]],
            flush=True,
        )
    d.r.t.a.verify(ref, paths)
    j.c.save(
        READY, cfg, {"refs": refs, "effects": effects}, lambda file: checked(file, True)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
