"""Use vacant final-layer ranks to separate routing from command completion."""

import math
import sys
from pathlib import Path

import dense_three_route_trace as tr
from binding_portable import checksum
from width_study import read

f, d, j, p = tr.f, tr.d, tr.j, tr.probe
c, w = f.c, f.c.w
SCRIPT = Path(__file__)
ROOT = p.ROOT / "fit"
BASE, OFF, CONTINUE, CHOOSE, BOTH, SWAP, RESET = (
    "base",
    "off",
    "continue",
    "choose",
    "both",
    "swap",
    "restore",
)
EDITS = (CONTINUE, CHOOSE, BOTH, SWAP)
ORDER = (BASE, OFF, *EDITS, RESET)
MARGIN = 4.0


def marker(key):
    if key not in f.CUTS:
        raise ValueError("Unexpected depth")
    return ROOT / (key + ".json")


def path(key, arm):
    marker(key)
    if arm not in EDITS:
        raise ValueError("Unexpected route edit")
    return ROOT / (key + "-" + arm + ".lora.gguf")


def config(key):
    return {
        "driver": checksum(SCRIPT),
        "trace": read(tr.marker(key))["digest"],
        "parent": f.deployment(key, f.TWICE)[1],
        "fit": read(f.READY)["digest"],
        "writer": checksum(Path(w.pair.__file__)),
    }


def checked(key, file=None, verify=False):
    doc = j.c.load(file or marker(key), config(key))
    _, ref, files, _ = f.deployment(key, f.TWICE)
    records = doc["files"]
    if (
        set(records) != set(EDITS)
        or len({x["adapter"] for x in records.values()} | {ref["adapter"]}) != 5
    ):
        raise ValueError("Missing independent edits")
    for arm, rec in records.items():
        dest = path(key, arm)
        if (
            rec != {**ref, "adapter": rec["adapter"]}
            or dest.stat().st_size != files[1].stat().st_size
            or (verify and checksum(dest) != rec["adapter"])
        ):
            raise ValueError("Changed size or adapter")
    if len(doc["stats"]) != 6 or not all(math.isfinite(v) for v in doc["stats"]):
        raise ValueError("Invalid fit metrics")
    return doc


def deployment(key, arm):
    if arm not in ORDER:
        raise ValueError("Unknown routing trial")
    n, ref, files, v = f.deployment(key, f.ZERO if arm == OFF else f.TWICE)
    if arm in EDITS:
        ref = checked(key)["files"][arm]
        files = (files[0], path(key, arm))
    return n, ref, files, v


def targets(info, roles, mid):
    import numpy as np

    y = np.zeros((len(info), 4))
    n = len(roles)
    if (
        info.shape != (len(info), 9)
        or len(mid) != len(info)
        or np.any(mid[:n])
        or not np.isfinite(info).all()
    ):
        raise ValueError("Invalid observations")
    y[mid, 0] = -np.maximum(0, info[mid, 1] - info[mid, 2] + MARGIN)
    opening = info[:n]
    ids = np.arange(n)
    group = np.where(roles[:, 0] < 0, 2, np.where(roles[:, 1] > 0, 0, 1))
    scores = np.c_[opening[:, 3:5], opening[:, 5:7].max(axis=1)]
    y[ids, group + 1] = opening[:, 8] - scores[ids, group] + MARGIN
    if np.min(y[ids, group + 1]) < MARGIN - 1.0e-6:
        raise ValueError("Wrong strongest competitor")
    return y


def solve(x, y, masks):
    import numpy as np

    if (
        not 0 < len(x) < x.shape[1]
        or y.shape != (len(x), 4)
        or masks.shape != (len(x), 2)
        or masks.dtype != bool
        or np.any(masks.all(axis=1))
    ):
        raise ValueError("Invalid fitting partitions")
    matrix = x @ x.T
    norms = matrix.diagonal()
    out = []
    for train, cols in ((masks[:, 0], slice(0, 1)), (masks[:, 1], slice(1, 4))):
        if not train.any() or np.any(y[~train, cols]):
            raise ValueError("Target outside training subset")
        regularizer = np.where(train, f.RIDGE, 1.0e-10) * norms[train].mean()
        system = matrix.copy()
        system.flat[:: len(system) + 1] += regularizer
        fit = x.T @ np.linalg.solve(system, y[:, cols])
        if not np.isfinite(fit).all() or np.max(np.abs(x[~train] @ fit)) > 0.001:
            raise ValueError("Protected states moved before storage")
        out.append(fit)
    return np.column_stack(out)


def training(key):
    import numpy as np

    rows = np.memmap(
        tr.checked(key), mode="r", dtype="<f4", shape=(tr.N, d.FEATURES + 9)
    )
    # Include only training subjects. The first 768 rows cover all openings.
    offset = []
    mid = []
    for ix, term in enumerate(q for q in tr.commands.manifest()[0] if q[3]):
        if term[0] < 12:
            offset.append(2 * p.N + ix)
            mid.append(term[4] != "end")
    if len(offset) != 744 or sum(mid) != 648 or max(offset) >= 2 * p.N + 744:
        raise ValueError("Changed training actions")
    ids = [*range(p.N), *offset]
    info = rows[ids, d.FEATURES :].astype(float)
    h = rows[ids, : d.FEATURES].astype(float) / info[:, 0, None]
    body = f.data(key)[0]
    x = np.vstack((h, body[: p.BOUND], body[d.GUARDS :]))
    y = np.zeros((len(x), 4))
    masks = np.zeros((len(x), 2), bool)
    masks[p.N : len(ids), 0] = mid
    masks[: p.N, 1] = True
    y[: len(ids)] = targets(info, p.labels(), masks[: len(ids), 0])
    if x.shape != (2760, d.FEATURES) or not np.isfinite(x).all():
        raise ValueError("Wrong state dimensions")
    return x, y, masks


def directions(head):
    import numpy as np

    # EOS, FACT, WEB, YES and NO. Apply the same increase to both verdicts.
    want = np.vstack((np.eye(4), np.eye(4)[-1]))
    axis = np.linalg.pinv(head) @ want
    if not np.allclose(head @ axis, want, atol=1.0e-8):
        raise ValueError("Unidentifiable output directions")
    return axis


def change(a, b, fit, axis, arm):
    import numpy as np

    if (
        arm not in EDITS
        or a.shape[0] != 16
        or b.shape[1] != 16
        or a.dtype != np.dtype("<f2")
        or b.dtype != a.dtype
        or a[9:].any()
        or b[:, 9:].any()
        or fit.shape != (a.shape[1], 4)
        or axis.shape != (len(b), 4)
    ):
        raise ValueError("Wrong rank layout")
    u, v = a.copy(), b.copy()
    for i in range(4):
        if (i == 0 and arm == CHOOSE) or (i != 0 and arm == CONTINUE):
            continue
        k = 3 - i if arm == SWAP and i in (1, 2) else i
        left, right = fit[:, i], axis[:, k]
        scale = np.sqrt(8 * np.max(np.abs(right)) / np.max(np.abs(left)))
        u[9 + i] = left * scale
        v[:, 9 + i] = 8 * right / scale
    if not np.isfinite(u).all() or not np.isfinite(v).all():
        raise ValueError("Adapter overflow")
    return u, v


def fit(key):
    import numpy as np

    import bit_tensors

    if marker(key).exists():
        return checked(key, verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(key)
    n, ref, files, _ = f.deployment(key, f.TWICE)
    verify = c.tr.r.t.a.verify
    verify(ref, files)
    x, y, masks = training(key)
    print("Verified training partition", key, len(x), masks.sum(axis=0), flush=True)
    coef = solve(x, y, masks)
    gg = bit_tensors.library()
    tensors = {z.name: z for z in gg.GGUFReader(str(files[0])).tensors}
    emb = tensors["token_embd.weight"]
    encoded = emb.data.reshape(131072, -1)[[2, *tr.WORDS]]
    head = gg.quants.dequantize(encoded, emb.tensor_type).reshape(5, w.W).astype(float)
    head *= tensors["output_norm.weight"].data.ravel().astype(float)
    axis = directions(head)
    adapter = gg.GGUFReader(str(files[1]))
    if adapter.fields["adapter.lora.alpha"].contents() != 2:
        raise ValueError("Wrong gain")
    old = {z.name: z.data.copy() for z in adapter.tensors}
    a, b = [f"blk.{25 - n}.ffn_down.weight" + s for s in (w.A, w.B)]
    refs = {}
    stats = []
    for arm in EDITS:
        updated = dict(old)
        updated[a], updated[b] = change(old[a], old[b], coef, axis, arm)
        dest = path(key, arm)
        w.pair.write(gg, dest, updated)
        saved = {z.name: z.data for z in gg.GGUFReader(str(dest)).tensors}
        if set(saved) != set(old) or any(
            not np.array_equal(v, saved[k]) for k, v in updated.items()
        ):
            raise ValueError("Wrong stored factors")
        if arm == BOTH:
            actual = (
                (x @ saved[a][9:13].astype(float).T)
                @ (head @ saved[b][:, 9:13].astype(float)).T
                / 8
            )
            ideal = (x @ coef) @ (head @ axis).T
            relative = np.linalg.norm(actual - ideal) / np.linalg.norm(ideal)
            guard = np.max(np.abs(actual[~masks.any(axis=1)]))
            if not relative < 0.01 or guard > 0.1:
                raise ValueError(f"Unexpected rounding {relative}, {guard}")
            for train, cols in ((masks[:, 0], slice(0, 1)), (masks[:, 1], slice(1, 4))):
                want = y[train, cols]
                stats.extend(
                    [
                        float(np.mean(np.max(np.abs(want), axis=1))),
                        float(
                            np.linalg.norm(actual[train, cols] - want)
                            / np.linalg.norm(want)
                        ),
                    ]
                )
            stats.extend([float(relative), float(guard)])
        refs[arm] = {**ref, "adapter": checksum(dest)}
    verify(ref, files)
    j.c.save(
        marker(key),
        cfg,
        {"files": refs, "stats": stats},
        lambda file: checked(key, file, True),
    )
    print("Verified route edit", key, stats, flush=True)


def job(key):
    from campaign import Work

    return Work(
        "route-fit-" + key,
        marker(key),
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--three-route-fit",
            key,
        ),
        (tr.marker(key),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit(sys.argv[1])
