"""Find interchangeable queries within each shared KV group using projected residuals."""

from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import dense_partial_fit as z
import dense_system as s
from binding_portable import checksum
from skills_probe import digest

q = z.q
ROOT = s.ROOT / "heads"
GRAM = ROOT / "moments.npy"
READY = ROOT / "moments.json"
ARMS = (MERGE, DROP, RANDOM) = ("merge", "drop", "random")
CHOICES = tuple(combinations(range(4), 2))
RIDGE = 0.001
SEED = 4981219
SHAPE = (26, 2, 8, 4, 2, 16, 16)


def config():
    return {
        "driver": checksum(Path(__file__)),
        "base": s.files(s.WIDE)[1],
        "history": digest(s.c.d.inputs()),
        "start": z.t.lock()["digest"],
        "source": [
            checksum(Path(m.__file__)) for m in (z, z.base, q, q.fit, q.m, q.m.base)
        ],
    }


def gram(x, w):
    """Return inner products of H_i O_j^T by contracting smaller covariances."""
    # x is groups x histories x heads x width. w has output features in place of histories.
    if x.shape[0] != w.shape[0] or x.shape[2:] != w.shape[2:] or x.ndim != 4:
        raise ValueError("Head layout")
    groups, _, heads, width = x.shape

    def cov(t):
        data = t.flatten(2)
        a = data.transpose(1, 2) @ data
        return (
            a.reshape(groups, heads, width, heads, width)
            .transpose(2, 3)
            .reshape(groups, heads**2, width**2)
        )

    result = cov(x) @ cov(w).transpose(1, 2)
    return (
        result.reshape(groups, heads, heads, heads, heads)
        .transpose(2, 3)
        .reshape(groups, heads**2, heads**2)
    )


def contrasts(x, tools):
    if not tools:
        return x[:, ::2] - x[:, 1::2]
    y = x.unflatten(1, (-1, 8))
    return (y[:, :, [0, 0, 3, 7]] - y[:, :, [2, 4, 6, 5]]).flatten(1, 2)


def moments(h, w):
    import torch

    if h.shape != (768, 4096) or w.shape != (3072, 4096):
        raise ValueError("Changed attention layout")

    def block(x):
        return x.float().reshape(len(x), 8, 4, 128).transpose(0, 1)

    data = block(h)
    weight = block(w)
    arms = []
    for arr in (data[:, :512], data[:, 512:]):
        entries = []
        for stage, x in enumerate(arr.chunk(4, dim=1)):
            delta = contrasts(x, stage == 3)
            entries.append(torch.stack((gram(x, weight), gram(delta, weight)), dim=1))
        arms.append(torch.stack(entries, dim=1))
    return torch.stack(arms).cpu().numpy()


def scales(arr):
    import numpy as np

    target = np.eye(4).ravel()
    power = target @ arr @ target
    if arr.shape[-2:] != (16, 16) or not np.isfinite(arr).all() or np.min(power) <= 0:
        raise ValueError("Invalid moment")
    return arr / power[..., None, None]


def fit(matrix, keep):
    import numpy as np

    if keep not in CHOICES or matrix.shape != (16, 16):
        raise ValueError("Invalid fit")
    # Coefficient [i,j] maps the i-th retained state through output slice j.
    retained = np.array(keep)
    removed = np.array([j for j in range(4) if j not in keep])
    slots = (4 * retained[:, None] + removed[None, :]).ravel()
    residual = np.eye(4)
    residual[retained, retained] = 0
    b = matrix[slots] @ residual.ravel()
    system = matrix[np.ix_(slots, slots)]
    coef = np.linalg.solve(system + RIDGE * np.eye(4), b)
    residual.ravel()[slots] = -coef
    err = residual.ravel() @ matrix @ residual.ravel() + RIDGE * (coef @ coef)
    return float(err), (np.eye(4) - residual)[retained]


def choices(training):
    import numpy as np

    if training.shape != (26, 8, 4, 2, 16, 16):
        raise ValueError("Use only the fitting split")
    matrices = scales(training.astype("d")).mean(axis=(2, 3))
    rng = np.random.default_rng(SEED)
    out = {k: [] for k in ARMS}
    for layer in matrices:
        for k in ARMS:
            out[k].append([])
        for m in layer:
            fits = [fit(m, c) for c in CHOICES]
            best = min(range(6), key=lambda i: fits[i][0])
            rand = int(rng.integers(6))
            for k, index in ((MERGE, best), (DROP, best), (RANDOM, rand)):
                keep = CHOICES[index]
                mix = fits[index][1] if k != DROP else np.eye(4)[list(keep)]
                out[k][-1].append([list(keep), mix.tolist()])
    return out


def losses(records, params):
    import numpy as np

    delta = np.zeros((26, 8, 4, 4))
    for layer, parts in enumerate(params):
        for g, (ids, mix) in enumerate(parts):
            delta[layer, g, ids] = mix
    diff = (delta - np.eye(4)).reshape(26, 1, 8, 1, 1, 16, 1)
    cost = (diff.swapaxes(-1, -2) @ scales(records) @ diff)[..., 0, 0]
    if not np.isfinite(cost).all() or cost.min() < -1e-5:
        raise ValueError("Invalid residual energy")
    return cost.clip(min=0)


def capture(engine, prior, ids):
    import torch

    layers = q.core.layers_of(engine)
    if len(layers) != 26:
        raise ValueError("Depth drift")
    records = [[] for _ in layers]

    def observe(index):
        def pre(module, args):
            x = args[0]
            if x.shape != (*tokens.shape, 4096):
                raise ValueError("Unexpected token projection")
            records[index].append(x[owners, final].detach().clone())

        return pre

    with torch.no_grad(), ExitStack() as stack:
        stack.enter_context(q.fit.attach(engine, z.r.anchor.SITES, prior))
        for i, layer in enumerate(layers):
            stack.enter_context(
                layer.self_attn.o_proj.register_forward_pre_hook(observe(i))
            )
        for start in range(0, len(ids), 16):
            sample = ids[start : start + 16]
            tokens, (owners, final, _) = q.pack(engine, [(x, [2]) for x in sample])
            result = q.core.backbone_of(engine)(
                input_ids=tokens, use_cache=False
            ).last_hidden_state
            if not torch.isfinite(result[owners, final]).all() or any(
                len(r) != start // 16 + 1 for r in records
            ):
                raise ValueError("Missing attention state")
            if (start + 16) % 128 == 0:
                print("Read", start + 16, "histories", flush=True)
    for i, layer in enumerate(layers):
        yield moments(torch.cat(records[i]), layer.self_attn.o_proj.weight.detach())


def checked(file=READY):
    data = s.c.load(file, config())
    if (
        checksum(GRAM) != data["moments"]
        or set(data["choices"]) != set(ARMS)
        or set(data["errors"]) != set(ARMS)
    ):
        raise ValueError("Changed measurements")
    for k, parts in data["choices"].items():
        if len(parts) != 26 or any(len(g) != 8 for g in parts):
            raise ValueError("Wrong groups")
        for group in parts:
            for ids, values in group:
                if (
                    tuple(ids) not in CHOICES
                    or len(values) != 2
                    or any(len(row) != 4 for row in values)
                ):
                    raise ValueError("Wrong assignment")
                if any(
                    values[i][j] != int(i == n)
                    for i in range(2)
                    for n, j in enumerate(ids)
                ):
                    raise ValueError("Changed retained path")
        if len(data["errors"][k]) != 2 or any(
            len(arr) != 4
            or any(
                len(pair) != 2 or any(not 0 <= x < float("inf") for x in pair)
                for pair in arr
            )
            for arr in data["errors"][k]
        ):
            raise ValueError("Incomplete moments")
    return data


def run():
    import numpy as np
    import torch

    if READY.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    s.verify(s.WIDE)
    _, engine, prior = z.load()
    original = q.m.base.fingerprint(engine.model)
    torch.set_float32_matmul_precision("highest")
    arr = np.stack(list(capture(engine, prior, s.c.d.inputs())))
    if (
        arr.shape != SHAPE
        or original != q.m.base.fingerprint(engine.model)
        or config() != cfg
    ):
        raise ValueError("Base mismatch")
    np.save(GRAM, arr, allow_pickle=False)
    arr = np.load(GRAM, allow_pickle=False).astype("d")
    moves = choices(arr[:, 0])
    errors = {k: losses(arr, j).mean(axis=(0, 2)).tolist() for k, j in moves.items()}
    doc = {"moments": checksum(GRAM), "choices": moves, "errors": errors}
    s.c.save(READY, cfg, doc, checked)
    print("Held-out head errors", {k: e[1] for k, e in errors.items()}, flush=True)


def job():
    from campaign import Work

    return Work(
        "head-capture",
        READY,
        ("./torch-run", "dense_head_capture.py"),
        (z.t.INPUTS, s.c.d.FIT, s.marker(s.WIDE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
