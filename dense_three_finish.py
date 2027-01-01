"""Self-distill stop margins into one rank of the final feed-forward projection."""

import math
from pathlib import Path

import dense_three_finish_trace as d
from binding_portable import checksum
from width_study import read

c, b, t, j = d.c, d.b, d.t, d.j
ROOT = d.ROOT
SCRIPT = Path(__file__)
READY = ROOT / "fit.json"
BASE, RESET = "base", "restore"
ZERO, PLUS, MINUS, TWICE = "zero", "fit", "reverse", "twice"
GAINS = {ZERO: 0, PLUS: 1, MINUS: -1, TWICE: 2}
ORDER = (BASE, *GAINS, RESET)
CUTS = d.MODELS[1:]
RIDGE = 0.001
EXTRA = 8 * (d.FEATURES + c.w.W)


def config():
    return {
        "driver": checksum(SCRIPT),
        "capture": checksum(d.SCRIPT),
        "measurements": [read(d.marker(k))["digest"] for k in d.MODELS],
        "base": read(t.f.READY)["digest"],
        "writer": checksum(Path(c.w.pair.__file__)),
    }


def data(key):
    import numpy as np

    raw = np.memmap(
        d.checked(key), dtype="<f4", mode="r", shape=(d.TOTAL, d.FEATURES + 3)
    )
    if not np.isfinite(raw).all() or not np.all(raw[:, -3] > 0):
        raise ValueError("Bad activation")
    return raw[:, :-3].astype(float) / raw[:, -3, None], raw[:, -2].astype(float) - raw[
        :, -1
    ]


def solve(x, y, n):
    import numpy as np

    if (
        x.ndim != 2
        or not 0 < n < len(x) < x.shape[1]
        or y.shape != (len(x) - n,)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Bad training states")
    # Allow duplicate guard rows by constructing an orthogonal basis of their span.
    from scipy.linalg import qr

    q, r, _ = qr(x[:n].T, mode="economic", pivoting=True)
    diag = np.abs(r.diagonal())
    rank = int(np.sum(diag > diag.max() * 1e-10))
    if rank == 0:
        raise ValueError("Empty guard span")
    q = q[:, :rank]
    after = x[n:]
    target = after - (after @ q) @ q.T
    gram = target @ target.T
    scale = gram.diagonal().mean()
    if not scale > 0:
        raise ValueError("No independent answer signal")
    gram.flat[:: len(gram) + 1] += scale * RIDGE
    coef = target.T @ np.linalg.solve(gram, y)
    coef -= q @ (q.T @ coef)
    if (
        not np.isfinite(coef).all()
        or np.max(np.abs(x[:n] @ coef)) > 1e-6
        or not np.linalg.norm(coef) > 0
    ):
        raise ValueError("Protected states moved")
    return coef


def augment(a, b, coef, axis, gain):
    import numpy as np

    rank, width = a.shape
    if not (
        rank == 8
        and b.shape[1] == rank
        and a.dtype == b.dtype == np.dtype("<f2")
        and coef.shape == (width,)
        and axis.shape == (len(b),)
        and gain in GAINS.values()
    ):
        raise ValueError("Unexpected adapter")
    x = np.pad(a, ((0, rank), (0, 0)))
    y = np.pad(2 * b, ((0, 0), (0, rank)))
    if not np.array_equal(b.astype(float), y[:, :rank].astype(float) / 2):
        raise ValueError("Changed inherited factors")
    scale = np.sqrt(8 * np.max(np.abs(axis)) / np.max(np.abs(coef)))
    x[rank] = coef * scale
    y[:, rank] = 8 * gain * axis / scale
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Overflow after rounding")
    return x, y


def path(key, arm):
    if key not in CUTS or arm not in GAINS:
        raise ValueError("Unknown repair")
    return ROOT / (key + "-" + arm + ".lora.gguf")


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    if set(doc) != set(CUTS):
        raise ValueError("Missing depth")
    for key, group in doc.items():
        ref = t.deployment(key)[1]
        if (
            set(group["files"]) != set(GAINS)
            or len({r["adapter"] for r in group["files"].values()}) != len(GAINS)
            or len(group["stats"]) != 7
            or any(not math.isfinite(v) for v in group["stats"])
        ):
            raise ValueError("Missing control or measurement")
        for arm, r in group["files"].items():
            if (
                r
                != {
                    **ref,
                    "adapter": r["adapter"],
                    "parameters": ref["parameters"] + EXTRA,
                    "bytes": ref["bytes"] + 2 * EXTRA,
                }
                or path(key, arm).stat().st_size
                != t.deployment(key)[2][1].stat().st_size + 2 * EXTRA
                or (verify and checksum(path(key, arm)) != r["adapter"])
            ):
                raise ValueError("Unmatched costs")
    return doc


def deployment(key, arm):
    if key not in CUTS or arm not in ORDER:
        raise ValueError("Unknown deployment")
    n, ref, files, v = t.deployment(key)
    if arm in (BASE, RESET):
        return n, ref, files, v
    return n, checked()[key]["files"][arm], (files[0], path(key, arm)), v


def fit():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    cfg = config()
    gg = bit_tensors.library()
    parent = data(t.ORIGINAL)[1][d.GUARDS :]
    verify = c.tr.r.t.a.verify
    doc = {}
    for key in CUTS:
        n, ref, files, _ = t.deployment(key)
        verify(ref, files)
        h, score = data(key)
        y = parent - score[d.GUARDS :]
        coef = solve(h, y, d.GUARDS)
        tensors = {u.name: u for u in gg.GGUFReader(str(files[0])).tensors}
        head = tensors["token_embd.weight"]
        eos = (
            gg.quants.dequantize(head.data.reshape(131072, -1)[2:3], head.tensor_type)
            .ravel()
            .astype(float)
        )
        eos *= tensors["output_norm.weight"].data.ravel().astype(float)
        if not np.isfinite(eos).all() or not np.linalg.norm(eos) > 0:
            raise ValueError("Invalid stop direction")
        axis = eos / (eos @ eos)
        adapter = gg.GGUFReader(str(files[1]))
        if adapter.fields["adapter.lora.alpha"].contents() != 2:
            raise ValueError("Changed LoRA gain")
        old = {p.name: p.data.copy() for p in adapter.tensors}
        a, bname = [
            f"blk.{25 - n}.ffn_down.weight" + suffix for suffix in (c.w.A, c.w.B)
        ]
        refs = {}
        stats = []
        for arm, gain in GAINS.items():
            new = dict(old)
            new[a], new[bname] = augment(old[a], old[bname], coef, axis, gain)
            dest = path(key, arm)
            c.w.pair.write(gg, dest, new)
            saved = {p.name: p.data.copy() for p in gg.GGUFReader(str(dest)).tensors}
            actual = (
                saved[a][8].astype(float) * (eos @ saved[bname][:, 8].astype(float)) / 8
            )
            change = h @ actual
            if np.linalg.norm(actual - coef * gain) > 0.002 * np.linalg.norm(
                coef
            ) * max(1, abs(gain)):
                raise ValueError("Unexpected rounding")
            if arm == PLUS:
                stats = [
                    int((parent > 0).sum()),
                    int((score[d.GUARDS :] > 0).sum()),
                    float(np.median(parent)),
                    float(np.median(score[d.GUARDS :])),
                    float(np.linalg.norm(y - change[d.GUARDS :]) / np.linalg.norm(y)),
                    float(np.max(np.abs(change[: d.GUARDS]))),
                    float(np.median(change[d.GUARDS :])),
                ]
            refs[arm] = {
                **ref,
                "adapter": checksum(dest),
                "parameters": ref["parameters"] + EXTRA,
                "bytes": ref["bytes"] + 2 * EXTRA,
            }
        verify(ref, files)
        doc[key] = {"files": refs, "stats": stats}
        print("Verified self-distillation", key, stats, flush=True)
    j.c.save(READY, cfg, doc, lambda file: checked(file, True))


def job():
    from campaign import Work

    return Work(
        "finish-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-finish"),
        tuple(d.marker(key) for key in d.MODELS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
