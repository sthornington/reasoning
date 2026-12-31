"""Transfer fixed input factors through four feed-forward cuts. Match a lost mean response."""

import math
from pathlib import Path

import dense_joint_native as n
import dense_rebalance_pack as packs
from binding_portable import checksum
from width_study import read

e, c = n.e, n.c
j, cap = e.j, e.cap
WIDTHS = tuple(f"{m}-{k}" for k in (16, 23) for m in ("peak", "guided"))
PLUS, MINUS = PAIR = ("plus", "minus")
BASE, EARLY, HOLD, START, BODY = e.RESTORE, e.EARLY, e.HOLD, e.START, e.BODY
ARMS = (*n.tap.FILES, *PAIR)
ROOT = e.ROOT / "channels"
DONE = ROOT / "identities.json"
SCRIPT = Path(__file__)


def owner(w):
    if w not in WIDTHS:
        raise ValueError("Unknown allocation")
    return packs.original if w.startswith("peak-") else packs.pack(int(w[-2:]))


def key(w, m):
    if w not in WIDTHS or m not in ARMS:
        raise ValueError("Unknown exchange")
    return w + "-" + m


def files(w, m):
    return owner(w).paths(w)[0], ROOT / (key(w, m) + ".gguf")


def config():
    return {
        "code": checksum(SCRIPT),
        "parent": e.config(),
        "edits": read(e.DONE)["digest"],
        "plans": {w: read(owner(w).DONE)["digest"] for w in WIDTHS},
        "loader": checksum(Path(n.__file__)),
    }


def checked(file=DONE, verify=False):
    data = c.load(file, config())
    if set(data["files"]) != {key(w, m) for w in WIDTHS for m in ARMS} or set(
        data["fit"]
    ) != set(WIDTHS):
        raise ValueError("Missing weights")
    for w in WIDTHS:
        pack = owner(w)
        ref = pack.checked()[w]
        if verify:
            pack.verify(w)
        if (
            len({data["files"][key(w, m)]["adapter"] for m in ARMS} | {ref["adapter"]})
            != len(ARMS) + 1
        ):
            raise ValueError("Identical files")
        for m in ARMS:
            rec = data["files"][key(w, m)]
            model, adapter = files(w, m)
            if (
                rec != {**ref, "adapter": rec["adapter"]}
                or rec["bytes"] != model.stat().st_size + adapter.stat().st_size
                or (verify and checksum(adapter) != rec["adapter"])
            ):
                raise ValueError("Changed cost or adapter")
        fit = data["fit"][w]
        if set(fit) != {START, *PAIR} or any(
            len(z) != 4 or not all(math.isfinite(v) and v >= 0 for v in z)
            for z in fit.values()
        ):
            raise ValueError("Bad response ratios")
    return data


def restrict(weights, keep):
    import numpy as np

    if len(keep) != 26 or any(
        not v or len(set(v)) != len(v) or min(v) < 0 or max(v) >= 33 for v in keep
    ):
        raise ValueError("Invalid channel order")
    out = {}
    for i in cap.f.SITES:
        l, r = cap.p.f.names(i)
        if weights[l].shape != (4, 8448) or weights[r].shape != (3072, 4):
            raise ValueError("Expected rank four")
        out[l] = np.ascontiguousarray(
            weights[l].reshape(4, 33, 256)[:, keep[i], :]
        ).reshape(4, -1)
        out[r] = weights[r]
    if weights.keys() != out.keys():
        raise ValueError("Unknown site")
    return out


def correction(full, start, hold, mean):
    import numpy as np

    x = mean.astype(float)
    value = start.astype(float) - hold
    if not (x @ x > 0 and np.isfinite(x).all() and np.isfinite(full).all()):
        raise ValueError("Empty mean")
    missing = full - value @ x
    delta = np.outer(missing, x / (x @ x))
    if not np.allclose((value + delta) @ x, full, rtol=1e-10, atol=1e-10):
        raise ValueError("Mean response mismatch")
    result = {
        m: (start.astype(float) + sign * delta).astype("<f2")
        for m, sign in zip(PAIR, (1, -1), strict=True)
    }
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Invalid correction")
    return result


def fit(rows, source, keep, x):
    import numpy as np

    l, r = cap.p.f.names(e.N)
    idx = packs.original.alloc.g.m.columns(keep[e.N])
    mu = x[1, :512].mean(axis=0, dtype=float)
    target = source[EARLY][l].astype(float) - source[HOLD][l]
    hold = rows[HOLD][l]
    edits = correction(target @ mu, rows[START][l], hold, mu[idx])
    for m, value in edits.items():
        rows[m] = {**rows[START], l: value}
    _, R = np.linalg.qr(source[HOLD][r].astype(float), mode="reduced")
    test = x[:, 512:].astype(float)
    goal = test @ (R @ target).T
    first = goal[1]
    later = goal[[0, 2, 3, 4, 5]]

    def energy(z):
        return float(np.square(z).sum(axis=-1).mean())

    if min(energy(first), energy(later)) <= 0:
        raise ValueError("Missing effects")
    small = test[:, :, idx]
    result = {}
    for m in (START, *PAIR):
        v = small @ (R @ (rows[m][l].astype(float) - hold)).T
        spill = v[[0, 2, 3, 4, 5]]
        result[m] = [
            energy(v[1]) / energy(first),
            energy(v[1] - first) / energy(first),
            energy(spill) / energy(first),
            energy(spill) / energy(later),
        ]
    return result


def run():
    import bit_tensors

    if DONE.is_file():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    wide = e.checked(verify=True)["files"]
    wide_ref, _ = packs.original.verify(packs.original.WIDE)
    if wide_ref["model"] != wide[e.key(e.WIDE, BASE)]["model"]:
        raise ValueError("Different original model")
    cap.wide.checked()
    cap.wide.native.checked()
    x = cap.f.s.ordered(*cap.data(cap.WIDE, cap.ON), e.N)
    gg = bit_tensors.library()
    source = {m: j.load(gg, e.files(e.WIDE, m)[1]) for m in n.tap.FILES}
    dual = j.load(gg, packs.original.paths(packs.original.WIDE)[1])
    saved, stats = {}, {}
    for w in WIDTHS:
        pack = owner(w)
        rec, (_, base) = pack.verify(w)
        keep = pack.alloc.checked()[w]["keep"]
        live = j.load(gg, base)
        same = restrict(dual, keep)
        if live.keys() != same.keys() or any(
            live[k].tobytes() != v.tobytes() for k, v in same.items()
        ):
            raise ValueError("Cannot reconstruct reference adapter")
        weights = {m: restrict(v, keep) for m, v in source.items()}
        stats[w] = fit(weights, source, keep, x)
        for m, tensors in weights.items():
            changes = {
                k: v for k, v in tensors.items() if live[k].tobytes() != v.tobytes()
            }
            if not changes or any(not k.endswith("lora_a") for k in changes):
                raise ValueError("Unexpected output change")
            path = files(w, m)[1]
            sha = e.write(gg, base, path, changes)
            saved[key(w, m)] = {**rec, "adapter": sha}
        print(
            "Verified factors", w, rec["parameters"], rec["bytes"], stats[w], flush=True
        )
    c.save(DONE, cfg, {"files": saved, "fit": stats}, lambda f: checked(f, True))


def job():
    from campaign import Work

    return Work(
        "channel-exports",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--joint-channels"),
        (e.DONE, packs.original.DONE, packs.pack(16).DONE, packs.pack(23).DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
