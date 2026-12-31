"""Transfer only the interaction of the observed value with the question."""

import sys
from itertools import product
from pathlib import Path

import dense_clutter_fit as base
from binding_portable import checksum
from width_study import read

cap, c, t, spare, prior = base.cap, base.c, base.cap.t, base.spare, base.prior
FILES = base.FILES
MIX, CENTER, OPPOSITE, FULL, HARD = RULES = (
    "interaction",
    "center",
    "opposite",
    "donor",
    "signed",
)
RESET = "revert"
ARMS = (*RULES, RESET)
RIDGE = 0.1
STABILIZE = 1e-7
SHAPE = (3, 8, 5, 2, 2)


def marker(k):
    return base.marker(k).parent / "response" / "fit.json"


def path(k, arm):
    if arm not in RULES:
        raise ValueError("Unrecognized rule")
    return marker(k).parent / (arm + ".gguf")


def config(k):
    return {
        "driver": checksum(Path(__file__)),
        "parent": base.config(k),
        "baseline": read(cap.models(k)[0].marker(k))["digest"],
        "donor": read(cap.stage(cap.WIDE).marker(cap.WIDE))["digest"],
        "inputs": checksum(Path(base.__file__)),
        "ridge": RIDGE,
        "stabilize": STABILIZE,
    }


def labels():
    expected = product(
        cap.cases.FORMS, range(8), (-10, -1, 0, 1, 10), (-2, 2), (True, False)
    )
    truth = list(base.labels()) * 3
    for q, values, label in zip(cap.cases.training(), expected, truth, strict=True):
        if tuple(
            q[v] for v in ("form", "identity", "step", "side", "above")
        ) != values or label != (1 if q["gold"] == "YES" else -1):
            raise ValueError("Misaligned histories or teacher")
    return truth


def interaction(m):
    return (
        m.mean(axis=3, keepdims=True)
        - m.mean(axis=(2, 3), keepdims=True)
        - m.mean(axis=(3, 4), keepdims=True)
        + m.mean(axis=(2, 3, 4), keepdims=True)
    )


def targets(original, wide, truth):
    import numpy as np

    a, w, y = (
        np.asarray(v, dtype=float).reshape(SHAPE) for v in (original, wide, truth)
    )
    if not (
        np.all(np.isfinite(a))
        and np.all(np.isfinite(w))
        and np.all(np.abs(y) == 1)
        and np.all(y[..., 0] == -y[..., 1])
        and np.all(y[:, :, :, 0] == y[:, :, :, 1])
        and np.all(y == y[:1])
    ):
        raise ValueError("Bad margin or unmatched teacher labels")
    remove = -a.mean(axis=(2, 3, 4), keepdims=True) + np.zeros_like(a)
    delta = interaction(w - a)
    shifts = np.stack(
        (remove + delta, remove, remove - delta, w - a, 3 * y - a), axis=-1
    )
    return shifts.reshape(a.size, len(RULES))


def solve(x, protected, shifts):
    import numpy as np

    if x.shape[1] != protected.shape[1] or len(x) != len(shifts):
        raise ValueError("Mismatched activation rows")
    g = protected @ protected.T
    g.flat[:: len(g) + 1] += STABILIZE
    p = x - (x @ protected.T) @ np.linalg.solve(g, protected)
    kernel = p @ p.T
    reg = RIDGE * np.mean(kernel.diagonal())
    if not reg > 0:
        raise ValueError("No remaining features")
    kernel.flat[:: len(kernel) + 1] += reg
    coef = np.linalg.solve(kernel, shifts)
    w = p.T @ coef
    if not np.isfinite(w).all() or np.max(np.abs(protected @ w)) > 0.01:
        raise ValueError("Projection failed")
    return w


def checked(k, file=None):
    doc = c.load(file or marker(k), config(k))
    joint = cap.models(k)[1]
    baseline = joint.checked(k)["edits"][joint.JOINT]
    if set(doc["edits"]) != set(RULES) or not 0 <= doc["error"] <= 0.5:
        raise ValueError("Incomplete transfer")
    for arm, edit in doc["edits"].items():
        if (
            any(edit[key] != baseline[key] for key in ("model", "bytes", "parameters"))
            or path(k, arm).stat().st_size != joint.path(k, joint.JOINT).stat().st_size
            or checksum(path(k, arm)) != edit["adapter"]
            or not all(0 <= edit[key] <= 0.1 for key in ("guard", "rounding", "drift"))
            or not 0 <= edit["rmse"] < 100
            or len(edit["right"]) != 3
            or any(not 0 <= i <= 160 for i in edit["right"])
        ):
            raise ValueError("Failed physical transfer")
    return doc


def run(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    capture = cap.stage(k)
    source = cap.models(k)[0]
    doc = cap.check(k)
    truth = np.array(labels())
    wide = cap.check(cap.WIDE)
    before = source.checked(k)
    if (
        doc["tokens"] != wide["tokens"]
        or doc["tokens"] != before["tokens"]
        or [r[:2] for r in doc["records"]] != [r[:2] for r in wide["records"]]
    ):
        raise ValueError("Mismatched features")
    info, (model, adapter) = capture.prior.pack.verify(k)
    width = info["widths"][-1]
    gg = bit_tensors.library()
    weights = {v.name: v for v in gg.GGUFReader(str(model)).tensors}
    ids = [*doc["tokens"], *spare.TOOLS]
    token = weights["token_embd.weight"]
    head = gg.dequantize(token.data.reshape(131072, -1)[ids], token.tensor_type).astype(
        float
    )
    head *= weights["output_norm.weight"].data.ravel()
    dual = (head.T @ np.linalg.inv(head @ head.T))[:, :2]
    if not np.allclose(head @ dual, np.eye(len(ids))[:, :2], atol=1e-9):
        raise ValueError("Readout constraint failed")
    mats = {v.name: v.data for v in gg.GGUFReader(str(adapter)).tensors}
    first, second = (mats[key] for key in (prior.A, prior.B))
    if first.shape != (32, width) or second.shape != (base.d.DIM, 32):
        raise ValueError("Incompatible adapter")
    arr = (
        np.fromfile(capture.trace(k), dtype="<f4")
        .reshape(cap.N, width + base.d.DIM)
        .astype(float)
    )
    arr /= np.sqrt(np.mean(arr[:, width:] ** 2, axis=1) + 1e-5)[:, None]
    x = arr[:, :width]
    rows = doc["records"]
    score = arr[:, width:] @ head[:-2].T
    error = float(np.abs(score - np.asarray([v[8:] for v in rows])).max())
    if not 0 <= error <= 0.5:
        raise ValueError(f"Bad activation readout {error}")
    old = (
        np.fromfile(source.trace(k), dtype="<f4")
        .reshape(source.N, width + base.d.DIM)
        .astype(float)
    )
    old /= np.sqrt(np.mean(old[:, width:] ** 2, axis=1) + 1e-5)[:, None]
    rest = old[:3200, :width].reshape(320, 10, width)[:, 2:].reshape(-1, width)
    guards = np.vstack((x[cap.PRIMARY : cap.PRIMARY + cap.PROTECTED], rest))
    if guards.shape != (3296, width):
        raise ValueError("Different protected histories")
    current = np.asarray(base.margins(rows[: cap.PRIMARY]))
    donor = base.margins(wide["records"][: cap.PRIMARY])
    y = targets(current, donor, truth)
    x = x[: cap.PRIMARY]
    learnt = solve(x, guards, y)
    edits = {}
    marker(k).parent.mkdir(exist_ok=True)
    for j, arm in enumerate(RULES):
        update = np.stack((learnt[:, j], -learnt[:, j]), axis=-1) / 2
        a, z = spare.append(first, second, update, dual)
        dest = path(k, arm)
        new = {**mats, prior.A: a, prior.B: z}
        save_adapter(gg, dest, new, len(new))
        actual = {v.name: v.data for v in gg.GGUFReader(str(dest)).tensors}
        if set(new) != set(actual) or any(
            not np.array_equal(v, actual[name]) for name, v in new.items()
        ):
            raise ValueError("Changed exported tensors")
        left, right = actual[prior.A], actual[prior.B]
        delta = spare.response(x, head, left, right, spare.SLOTS)
        keep = spare.response(guards, head, left, right, spare.SLOTS)
        effect = delta[:, 0] - delta[:, 1]
        hits = ((current + effect) * truth > 0).reshape(3, 160).sum(axis=1).tolist()
        edits[arm] = {
            **{v: info[v] for v in ("model", "parameters", "bytes")},
            "adapter": checksum(dest),
            "guard": float(np.abs(keep).max()),
            "drift": float(np.abs(delta[:, 2:]).max()),
            "rounding": float(np.abs(delta[:, :2] - x @ update).max()),
            "rmse": float(np.mean((effect - y[:, j]) ** 2) ** 0.5),
            "right": hits,
        }
        print(
            "Fitting estimate", k, arm, hits, "guard", edits[arm]["guard"], flush=True
        )
    c.save(marker(k), cfg, {"edits": edits, "error": error}, lambda p: checked(k, p))


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "response-fit-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--response-fit", k),
            (
                cap.stage(k).marker(k),
                cap.stage(cap.WIDE).marker(cap.WIDE),
                cap.models(k)[0].marker(k),
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
