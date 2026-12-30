"""Supervised reduced-rank prediction from retained parent or live compact features."""

import os
from pathlib import Path

import dense_survivor_capture as cap
from binding_portable import checksum
from width_study import read

p, c, n, v = cap.p, cap.c, cap.n, cap.v
f = p.f
ROOT = cap.ROOT / "predict"
DONE = ROOT / "weights.json"
WIDE, LIVE, LEVEL = ARMS = ("wide", "live", "levels")
SKETCH = 224
RIDGE = 1e-3
SEED = 933511


def key(layout, arm):
    if layout not in cap.LAYOUTS or arm not in ARMS:
        raise ValueError("Unknown fit")
    return layout + "-" + arm


def path(layout, arm):
    return ROOT / (key(layout, arm) + ".gguf")


def config():
    return {
        "source": checksum(Path(__file__)),
        "features": [read(cap.marker(k))["digest"] for k in cap.LAYOUTS],
        "generator": cap.config(),
        "math": p.setup(),
        "seed": SEED,
        "sketch": SKETCH,
        "ridge": RIDGE,
    }


def weights(y, paired):
    """Give last and combined earlier positions equal mass when both exist."""
    import numpy as np

    if y.ndim != 3 or y.shape[0] not in (1, 6) or y.shape[1] != 768:
        raise ValueError("Missing positions")
    last = f.metric(y[0, :512])
    if not paired:
        last = last[:512] * np.sqrt(2)
    if len(y) == 1:
        return last, None
    earlier = np.linalg.norm(y[1:, :512].astype("d"), axis=(1, 2)) * np.sqrt(5)
    if not np.isfinite(earlier).all() or not (earlier > 0).all():
        raise ValueError("Degenerate earlier outputs")
    return last, earlier


def transform(x, metric):
    import torch

    last, earlier = metric

    def send(a):
        return torch.as_tensor(a, dtype=x.dtype, device=x.device)

    z = send(last) @ x[0, :512]
    if earlier is None:
        return z
    stack = x[1:, :512] / send(earlier)[:, None, None]
    return torch.cat((z, stack.flatten(0, 1)), dim=0)


def solve(x, y, omega, rank=f.RANK):
    """Ridge regression of rank r inside a randomized input subspace."""
    import torch

    if (
        x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or omega.ndim != 2
        or omega.shape[0] != x.shape[1]
        or not 1 <= rank <= min(y.shape[1], omega.shape[1], x.shape[1], len(x))
        or omega.shape[1] > x.shape[1]
    ):
        raise ValueError("Incompatible fit")
    if not all(torch.isfinite(a).all() for a in (x, y, omega)):
        raise ValueError("Invalid training data")
    q = omega
    for _ in range(2):
        q = torch.linalg.qr(x.T @ (x @ q), mode="reduced").Q
    features = (x @ q).double()
    gram = features.T @ features
    penalty = RIDGE * gram.diagonal().mean()
    if not penalty > 0:
        raise ValueError("No signal")
    gram.diagonal().add_(penalty)
    chol = torch.linalg.cholesky(gram)
    cross = features.T @ y.double()
    white = torch.linalg.solve_triangular(chol, cross, upper=False)
    energy = white @ white.T
    vals, u = torch.linalg.eigh(energy)
    if not vals[-rank] > vals[-1] * 1e-12:
        raise ValueError("Missing predictive rank")
    basis = u[:, -rank:]
    a = torch.linalg.solve_triangular(chol.T, basis, upper=True)
    b = basis.T @ white
    if not torch.allclose(
        a.T @ gram @ a,
        torch.eye(rank, dtype=a.dtype, device=x.device),
        atol=1e-7,
        rtol=1e-6,
    ):
        raise ValueError("Unstable regression")
    return q.double() @ a, b


def ordered(last, other, i):
    import numpy as np

    z = last[:, i][None]
    if i == 25:
        return z
    return np.concatenate((z, other[:, i].transpose(1, 0, 2)), axis=0)


def evaluate(x, y, target, mat, i):
    """All three fits are checked on the same compact features."""
    import torch

    l, r = f.names(i)
    a, b = [
        torch.tensor(z, device=x.device, dtype=x.dtype)
        for z in (mat[l][4:], mat[r][:, 4:])
    ]
    err = (target[:, 512:] - (x[:, 512:] @ a.T) @ b.T * 0.25).cpu().numpy()
    return f.losses(y[0, 512:], err[0])


def records(dest=DONE):
    doc = c.load(dest, config())
    keys = {key(k, arm) for k in cap.LAYOUTS for arm in ARMS}
    if (
        set(doc["weights"]) != keys
        or len(set(doc["weights"].values())) != len(keys)
        or set(doc["losses"]) != keys
    ):
        raise ValueError("Missing fitted files")
    for k in cap.LAYOUTS:
        for arm in ARMS:
            scores = doc["losses"][key(k, arm)]
            if (
                len(scores) != 26
                or any(
                    len(row) != 2 or not all(0 <= x < 1e9 for x in row)
                    for row in scores
                )
                or path(k, arm).stat().st_size != p.paths(k)[1].stat().st_size
            ):
                raise ValueError("Incomplete test or unequal deployment")
    return doc


def build():
    if DONE.exists():
        return records()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "3"
    import numpy as np
    import torch

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    cfg = config()
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    cap.a.checked()
    cap.a.native.checked()
    c.verify_source()
    gg = bit_tensors.library()
    source = load(gg, c.TOOL)
    tables = {t.name: t for t in gg.GGUFReader(str(c.BASE)).tensors}
    cuts = p.files()["layers"]
    _, last = p.measurements()
    other = np.memmap(cap.a.BINARY, mode="r", dtype="<f4", shape=(768, 25, 5, f.FULL))
    data = {}
    refs = {}
    for k in cap.LAYOUTS:
        p.verify(k)
        cap.checked(k)
        data[k] = cap.measurements(k)
        refs[k] = load(gg, p.paths(k)[1])
    fits = {key(k, arm): {} for k in cap.LAYOUTS for arm in ARMS}
    losses = {z: [] for z in fits}

    def gpu(x):
        return torch.tensor(x, device="cuda", dtype=torch.float32)

    for i, layer in enumerate(cuts):
        left, right = f.names(i)
        matrix = tables[f"blk.{i}.ffn_down.weight"]
        down = gpu(gg.dequantize(matrix.data, matrix.tensor_type).squeeze())
        if left in source:
            down = down + 2 * (gpu(source[right]) @ gpu(source[left]))
        full = gpu(ordered(last, other, i))
        y = (full @ down.T).cpu().numpy()
        scales = {flag: weights(y, flag) for flag in (False, True)}
        omega = gpu(
            np.random.default_rng(SEED + i).standard_normal((cap.WIDTH, SKETCH))
        )
        for k in cap.LAYOUTS:
            drop = layer["scores"][k]["drop"]
            kept = f.columns([j for j in range(f.GROUPS) if j not in drop])
            di = torch.tensor(f.columns(drop), device="cuda")
            target = full.index_select(2, di) @ down.index_select(1, di).T
            wide = full.index_select(2, torch.tensor(kept, device="cuda"))
            live = gpu(ordered(*data[k], i))
            for arm in ARMS:
                z = key(k, arm)
                scale = scales[arm != LEVEL]
                x = wide if arm == WIDE else live
                a, b = solve(transform(x, scale), transform(target, scale), omega)
                mat = f.factors(i, source, kept, (a.cpu().numpy(), b.cpu().numpy()))
                if (
                    refs[k][left][:4].tobytes() != mat[left][:4].tobytes()
                    or refs[k][right][:, :4].tobytes() != mat[right][:, :4].tobytes()
                ):
                    raise ValueError("Changed search factors")
                fits[z].update(mat)
                losses[z].append(evaluate(live, y, target, mat, i))
        print("Verified predictive repair", i, flush=True)
    saved = {}
    for k in cap.LAYOUTS:
        p.verify(k)
        for arm in ARMS:
            z = key(k, arm)
            file = path(k, arm)
            save_adapter(gg, file, fits[z], 52)
            actual = load(gg, file)
            if set(actual) != set(fits[z]) or any(
                actual[j].tobytes() != w.tobytes() for j, w in fits[z].items()
            ):
                raise ValueError("Serialization mismatch")
            saved[z] = checksum(file)
    if cfg != config():
        raise ValueError("Changed fitting inputs")
    c.save(DONE, cfg, {"weights": saved, "losses": losses}, records)


def job():
    from campaign import Work

    return Work(
        "survivor-predict",
        DONE,
        ("./torch-run", "dense_survivor_fit.py"),
        tuple(cap.marker(k) for k in cap.LAYOUTS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
