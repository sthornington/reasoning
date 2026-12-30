"""Fit a fixed set of retained directions across positions of the same prompts."""

import os
from pathlib import Path

import dense_position_capture as cap
from binding_portable import checksum
from width_study import read

n = cap.n
c, p, e = n.c, n.p, n.e
f = p.f
ROOT = cap.ROOT / "fit"
DONE = ROOT / "weights.json"
ALL, ZERO, SITE = ARMS = ("context", "zero", "block2")
REFERENCE = "last"


def key(k, arm):
    if k not in e.LAYOUTS or arm not in ARMS:
        raise ValueError("Unknown position fit")
    return k + "-" + arm


def path(k, arm):
    return ROOT / (key(k, arm) + ".gguf")


def config():
    return {
        "source": checksum(Path(__file__)),
        "capture": read(cap.SEEN)["digest"],
        "cuts": read(p.DONE)["digest"],
        "reference": cap.config(),
        "fit": 512,
    }


def regress(x, y, history, target):
    """The final examples have unit total scale, as do earlier examples combined."""
    import numpy as np

    if (
        x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or history.ndim != 2
        or target.ndim != 2
        or len(history) != len(target)
        or history.shape[1] != x.shape[1]
        or target.shape[1] != y.shape[1]
    ):
        raise ValueError("Unmatched samples")
    if not all(np.isfinite(q).all() for q in (x, y, history, target)):
        raise ValueError("Nonfinite reconstruction")
    gram = x.T @ x + history.T @ history
    cross = x.T @ y
    if np.linalg.eigvalsh(gram)[0] <= 1e-10 * np.trace(gram):
        raise ValueError("Unstable output basis")
    result = {}
    for arm, rhs in ((ALL, cross + history.T @ target), (ZERO, cross)):
        b = np.linalg.solve(gram, rhs)
        if not np.allclose(gram @ b, rhs, atol=1e-10, rtol=1e-6):
            raise ValueError("Reconstruction failed")
        result[arm] = b
    return result


def scale(z, y, desired):
    import numpy as np

    if (
        len(z) != 1 + cap.COUNT
        or z.shape[:2] != (1 + cap.COUNT, 768)
        or y.shape != desired.shape
        or y.shape[:2] != z.shape[:2]
    ):
        raise ValueError("Malformed features")
    w = f.metric(y[0, :512])
    denom = np.asarray([np.linalg.norm(u.astype("d")) for u in y[1:, :512]]) * np.sqrt(
        cap.COUNT
    )
    if not np.all(denom > 0):
        raise ValueError("Degenerate branch")

    def earlier(a):
        return (a[1:, :512] / denom[:, None, None]).reshape(-1, a.shape[-1])

    return w @ z[0, :512], w @ desired[0, :512], earlier(z), earlier(desired)


def error(y, target, guess):
    import numpy as np

    def norm(x):
        return float(np.sum(x * x, dtype="d"))

    actual = y[:, 512:]
    difference = target[:, 512:] - guess[:, 512:]
    ratios = [norm(a) / norm(b) for a, b in zip(difference, actual, strict=True)]
    return [ratios[0], ratios[1], sum(ratios[2:]) / (cap.COUNT - 1)]


def outputs(x, down, rec, src, layer):
    import numpy as np
    import torch

    remove = rec["drop"]
    kept = f.columns([j for j in range(f.GROUPS) if j not in remove])
    ix = torch.tensor(f.columns(remove), device=x.device)
    left, right = f.names(layer)
    a = src[left][4:].astype("f")
    b = src[right][:, 4:].astype("f")
    original = x @ down.T
    target = x.index_select(2, ix) @ down.index_select(1, ix).T
    design = (
        x.index_select(2, torch.tensor(kept, device=x.device))
        @ torch.tensor(a.T, device=x.device)
    ) * 0.25
    y, goal, z = (q.cpu().numpy() for q in (original, target, design))
    xx, yy, history, hist_goal = scale(z, y, goal)
    weights = regress(xx, yy, history, hist_goal)
    fits = {k: v.astype("<f2").T.copy() for k, v in weights.items()}
    if any(not np.isfinite(v).all() for v in fits.values()):
        raise ValueError("Invalid exported columns")
    scores = {REFERENCE: error(y, goal, z @ b.T)}
    for k, w in fits.items():
        scores[k] = error(y, goal, z @ w.T.astype("f"))
    return fits, scores


def verify(k, arm):
    src = files()["weights"][key(k, arm)]
    if checksum(path(k, arm)) != src:
        raise ValueError("Different deployment")
    return src


def files(file=DONE):
    data = c.load(file, config())
    weights = data["weights"]
    if (
        set(weights) != {key(k, a) for k in e.LAYOUTS for a in ARMS}
        or len(set(weights.values())) != 6
        or set(data["scores"]) != set(e.LAYOUTS)
    ):
        raise ValueError("Missing fits")
    for k in e.LAYOUTS:
        if (
            any(
                path(k, arm).stat().st_size != e.path(k, 0).stat().st_size
                for arm in ARMS
            )
            or len(data["scores"][k]) != cap.LAYERS
        ):
            raise ValueError("Unequal costs or missing layer")
        for row in data["scores"][k]:
            if set(row) != {REFERENCE, ALL, ZERO} or any(
                len(vals) != 3 or any(not 0 <= v < 1e9 for v in vals)
                for vals in row.values()
            ):
                raise ValueError("Unverified diagnostic")
    return data


def build():
    if DONE.exists():
        return files()
    os.environ["OMP_NUM_THREADS"] = "3"
    os.environ["OPENBLAS_NUM_THREADS"] = "3"
    import numpy as np
    import torch

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    cap.checked()
    cap.native.checked()
    c.verify_source()
    gg = bit_tensors.library()
    layers = p.files()["layers"]
    parent = {t.name: t for t in gg.GGUFReader(str(c.BASE)).tensors}
    adapter = load(gg, c.TOOL)
    source = {}
    for k in e.LAYOUTS:
        p.verify(k)
        source[k] = load(gg, e.path(k, 0))
    changes = {k: {arm: {} for arm in ARMS} for k in e.LAYOUTS}
    scores = {k: [] for k in e.LAYOUTS}
    previous = np.memmap(
        cap.BINARY, mode="r", dtype="<f4", shape=(768, cap.LAYERS, cap.COUNT, f.FULL)
    )
    _, last = p.measurements()
    for i in range(cap.LAYERS):
        left, right = f.names(i)
        states = np.concatenate(
            (last[:, i][:, None], previous[:, i]), axis=1
        ).transpose(1, 0, 2)
        x = torch.tensor(states, device="cuda", dtype=torch.float32)
        t = parent[f"blk.{i}.ffn_down.weight"]
        w = torch.tensor(
            gg.dequantize(t.data, t.tensor_type).squeeze(),
            dtype=torch.float32,
            device="cuda",
        )
        if left in adapter:
            w = w + 2 * (
                torch.tensor(adapter[right].astype("f"), device="cuda")
                @ torch.tensor(adapter[left].astype("f"), device="cuda")
            )
        for k in e.LAYOUTS:
            new, record = outputs(x, w, layers[i]["scores"][k], source[k], i)
            scores[k].append(record)
            for arm in ARMS:
                if arm == SITE and i != 2:
                    continue
                b = source[k][right].copy()
                b[:, 4:] = new[ALL if arm == SITE else arm]
                changes[k][arm][right] = b
        del x, w
        print("Refit layer", i, flush=True)
    saved = {}
    for k in e.LAYOUTS:
        for arm, edits in changes[k].items():
            file = path(k, arm)
            expected = {**source[k], **edits}
            save_adapter(gg, file, expected, len(expected))
            actual = load(gg, file)
            if actual.keys() != source[k].keys() or any(
                not np.array_equal(actual[name], item)
                for name, item in expected.items()
            ):
                raise ValueError("Changed exported factors")
            for i in range(26):
                a, b = f.names(i)
                if (
                    not np.array_equal(actual[a], source[k][a])
                    or not np.array_equal(actual[b][:, :4], source[k][b][:, :4])
                    or (
                        np.array_equal(actual[b], source[k][b])
                        != (i == 25 or arm == SITE and i != 2)
                    )
                ):
                    raise ValueError("Unexpected edit site")
            saved[key(k, arm)] = checksum(file)
    c.save(DONE, cfg, {"weights": saved, "scores": scores}, files)
    print("Verified six fixed-size edits", flush=True)


def job():
    from campaign import Work

    return Work(
        "position-refit", DONE, ("./torch-run", "dense_position_fit.py"), (cap.SEEN,)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
