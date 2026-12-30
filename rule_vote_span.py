"""Write the two-layer update at its measured endpoint, with and without added rank."""

import math
from statistics import median

import rule_vote_rank as rank
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

v, f = rank.v, rank.f
PARENT = rank.PARENT
ROOT = rank.ROOT.parent / "span"
DONE = ROOT / "fit.json"
ARMS = ("span-zero", "span-add", "span-reverse", "span-active", "span-weight")
reset = "span-origin"
CONTROLS = {a: (PARENT, *(b for b in ARMS if b != a)) for a in ARMS}
PREFIX = "blk.23.ffn_down.weight.lora_"
WIDTH = 7680
HIDDEN = 3072
RIDGE = 0.0001


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unregistered compression")
    return ROOT / (arm + ".gguf")


def model(arm):
    path(arm)
    return v.BASE


def job():
    import rule_vote_span_inputs as inp
    from campaign import Work

    return Work(
        "vote-span-fit",
        DONE,
        ("./torch-run", "rule_vote_span.py"),
        (rank.PASS, inp.DONE),
    )


def config():
    import rule_vote_span_inputs as inp

    return {
        "version": 1,
        "arm": list(ARMS),
        "parent": PARENT,
        "input": digest(read(inp.DONE)),
        "selection": read(rank.DONE)["digest"],
        "exchange": read(inp.k.swap.DONE)["digest"],
        "states": read(inp.k.tr.DONE)["trace"],
        "ridge": RIDGE,
        "endpoint": 23,
    }


def calibrate(positions, base, swapped):
    if (
        len(positions) != 8
        or len(set(positions)) != 8
        or not set(positions) <= set(range(13, 216, 18))
    ):
        raise ValueError("Changed split or target count")
    ratios = []
    for i in positions:
        start = f.margin(base[i])
        drop = start - f.margin(swapped[str(i)])
        if not math.isfinite(drop) or start <= 0:
            raise ValueError("Wrong baseline")
        if drop > 0:
            ratios.append((start + 1) / drop)
    if len(ratios) < 5:
        raise ValueError("Unsupported intervention")
    return max(0.5, min(3.0, median(ratios)))


def direction(indices, path=None):
    import numpy as np

    import rule_vote_trace as tr

    trace = np.memmap(
        path or tr.TRACE, mode="r", dtype="<f4", shape=(216, tr.STRIDE // 4)
    )
    h = trace[:216, : 52 * HIDDEN].reshape(216, 52, HIDDEN)
    ids = np.asarray(indices)

    def delta(i):
        return h[i, 47].astype("d") - h[i, 43]

    return (delta(ids + 1) - delta(ids)).mean(axis=0)


def covariance(source=None):
    import numpy as np
    import torch

    import rule_vote_span_inputs as inp

    if source is not None:
        inp = source
    width = inp.WIDTH
    # The captured final normalized vector and scores following each prompt
    # are for identity checking only. They never enter the design matrix.
    buf = np.memmap(inp.TRACE, dtype="<f4", mode="c")
    ends = []
    block = []
    gram = torch.zeros((width, width), dtype=torch.float64, device="cuda")

    def accumulate():
        x = torch.cat(block, dim=0)
        gram.addmm_(x.T, x)
        block.clear()

    for j, (pos, n) in enumerate(inp.offsets(inp.rows())):
        x = torch.from_numpy(buf[pos // 4 : pos // 4 + n * width].reshape(n, width)).to(
            device="cuda", dtype=torch.float64
        )
        ends.append(x[-1].clone())
        block.append(x[:-1] / math.sqrt(n - 1))
        if (j + 1) % 24 == 0:
            accumulate()
    if block or len(ends) != 240:
        raise ValueError("Wrong calibration size")
    final = torch.stack(ends)
    gram.addmm_(final.T, final)
    if not torch.isfinite(gram).all():
        raise ValueError("Nonfinite key")
    return final, gram


def key(final, gram, indices):
    import torch

    penalty = RIDGE * final.square().sum(dim=1).mean()
    normal = gram.clone()
    normal.diagonal().add_(penalty)
    rhs = final[indices].sum(dim=0)
    a = torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(normal)).flatten()
    response = final @ a
    gain = response[indices].mean().item()
    if not 0 < gain <= 1.001:
        raise ValueError("Unstable response")
    a = a / gain
    response = final @ a
    other = torch.ones(len(response), dtype=torch.bool, device=final.device)
    other[indices] = False
    prev = (a @ gram @ a - response.square().sum()).item()
    diagnostic = {
        "unscaled": gain,
        "other": response[other].square().mean().sqrt().item(),
        "prefix": math.sqrt(max(0, prev) / len(final)),
        "penalty": penalty.item(),
    }
    return a.cpu().numpy(), diagnostic


def folded(a, b, gram=None):
    """Find the leading output subspace of B A X' via a small symmetric eigensystem."""
    import numpy as np

    q, r = np.linalg.qr(b, mode="reduced")
    small = r @ a
    cov = (small if gram is None else small @ gram) @ small.T
    eig, u = np.linalg.eigh((cov + cov.T) * 0.5)
    basis = u[:, ::-1][:, :4]
    if eig[-4] <= 0:
        raise ValueError("Rank-deficient projection")
    # Rank four and alpha eight imply a factor of two in the runtime.
    return basis.T @ small / 2, q @ basis


def factors(original_a, original_b, k, u, gram):
    import numpy as np

    a = np.vstack([original_a, k])
    b = np.column_stack([2 * original_b, u])
    for sign in (0, 1, -1):
        wide_a = np.pad(a, ((0, 3), (0, 0)))
        wide_b = np.pad(b, ((0, 0), (0, 3)))
        wide_b[:, 4] *= sign
        yield wide_a, wide_b
    yield folded(a, b, gram)
    yield folded(a, b)


def residual(a, b, c, d, gram):
    """Relative squared output error on actual prefix and final activations."""
    import numpy as np

    left = np.concatenate((b, -d), axis=1)
    right = np.vstack([a, c])

    def size(x, y):
        h = (y if gram is None else y @ gram) @ y.T
        return float(((x.T @ x) * h).sum())

    return max(0.0, size(left, right)) / size(d, c)


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed intervention")
    base = read(v.p.DONE)["data"]["files"][PARENT]
    files = data["files"]
    if set(files) != set(ARMS) or len({x["sha256"] for x in files.values()}) != 5:
        raise ValueError("Missing or identical adapters")
    for arm in ARMS:
        x = files[arm]
        added = 4 * (WIDTH + HIDDEN) if arm in ARMS[:3] else 0
        if (
            any(x[name] != base[name] for name in ("widths", "model"))
            or x["parameters"] != base["parameters"] + added
            or x["bytes"] != base["bytes"] + 2 * added
            or x["adapter"] != path(arm).stat().st_size
            or x["bytes"] != x["adapter"] + v.BASE.stat().st_size
            or x["sha256"] != checksum(path(arm))
            or not all(
                0 <= x[n] < math.inf for n in ("activation_error", "weight_error")
            )
        ):
            raise ValueError("Unexpected deployment or diagnostic")
    return data


def run():
    import numpy as np

    import bit_tensors
    import rule_vote_span_inputs as inp
    import rule_vote_swap as swap

    ROOT.mkdir(exist_ok=True, parents=True)
    setup = config()
    inp.checked()
    swap.d.checked()
    gate = rank.records()["screen"]
    if gate != rank.screen() or not gate["passed"]:
        raise ValueError("Changed teacher selection")
    base = v.p.records()["files"][PARENT]
    if checksum(v.ADAPTER) != base["sha256"] or checksum(v.BASE) != base["model"]:
        raise ValueError("Different base")
    indices = gate["indices"]
    gain = calibrate(
        indices, swap.gpu.checked("parent")["cross"], swap.checked()["scores"]["99"]
    )
    u = direction(indices) * gain
    print("Calibrated", len(indices), gain, flush=True)
    final, g = covariance()
    a, stats = key(final, g, indices)
    gram = g.cpu().numpy()
    print("Fitted", stats, flush=True)
    gg = bit_tensors.library()
    old = gg.GGUFReader(str(v.ADAPTER))
    matrices = {t.name: t.data.copy() for t in old.tensors}
    first, second = PREFIX + "a", PREFIX + "b"
    oa, ob = matrices[first].astype("d"), matrices[second].astype("d")
    if (
        oa.shape != (4, WIDTH)
        or ob.shape != (HIDDEN, 4)
        or float(old.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8.0
    ):
        raise ValueError("Unexpected original projection")
    target_a = np.vstack([oa, a])
    target_b = np.column_stack([2 * ob, u])
    files = {}
    for arm, (x, y) in zip(ARMS, factors(oa, ob, a, u, gram), strict=True):
        x = np.ascontiguousarray(x, dtype="f2")
        y = np.ascontiguousarray(y, dtype="f2")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Rounding overflow")
        if len(x) == 8 and (
            not np.array_equal(x[:4], oa) or not np.array_equal(y[:, :4], 2 * ob)
        ):
            raise ValueError("Parent scale changed")
        rank.save_adapter(gg, path(arm), {**matrices, first: x, second: y}, 32)
        a_new = x.astype("d")
        b_new = y.astype("d") * (8 / len(x))
        active = residual(a_new, b_new, target_a, target_b, gram)
        raw = residual(a_new, b_new, target_a, target_b, None)
        size = path(arm).stat().st_size
        files[arm] = {
            "model": base["model"],
            "widths": base["widths"],
            "parameters": base["parameters"] + x.size + y.size - oa.size - ob.size,
            "bytes": size + v.BASE.stat().st_size,
            "adapter": size,
            "sha256": checksum(path(arm)),
            "activation_error": active,
            "weight_error": raw,
        }
        print(arm, size, active, raw, flush=True)
    data = {"calibration": stats, "gain": gain, "files": files}
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": setup, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)


if __name__ == "__main__":
    run()
