"""A fixed layer-20 subspace learned solely from training interventions."""

import math
from pathlib import Path

import dense_contrast as d
from binding_portable import checksum
from width_study import read

f, r, q, c = d.f, d.r, d.q, d.c
ROOT = d.ROOT / "shared"
DONE = ROOT / "transfer.json"
RANK = 4
SEED = 204831
SHARED, DRIFT, NEGATIVE, TOKEN = ARMS = ("shared", "drift", "negative", "token")
EXTRA = RANK * (f.f.WIDTH + q.m.HIDDEN)
GROUPS = (
    ("source", (0, 1)),
    ("stop", (2, 3)),
    ("verdict", (4, 5)),
    ("logic", (6,)),
    ("riddle", (7,)),
    ("all", tuple(range(8))),
)


def leading(x):
    import torch

    if x.ndim != 2 or min(x.shape) < RANK or not torch.isfinite(x).all():
        raise ValueError("Missing input vectors")
    # Solve the smaller sample-space eigenproblem. Reconstruct right singular vectors.
    z = x.double()
    vals, u = torch.linalg.eigh(z @ z.T)
    if not vals[-RANK] > vals[-1] * 1e-10:
        raise ValueError("No fourth direction")
    basis = (z.T @ u[:, -RANK:]) / vals[-RANK:].sqrt()
    if not torch.allclose(
        basis.T @ basis, torch.eye(RANK, dtype=z.dtype, device=z.device), atol=1e-7
    ):
        raise ValueError("Nonorthogonal basis")
    return basis.float()


def spaces(train, passed):
    import torch

    if train.shape[:-1] != passed.shape or passed.dtype != torch.bool:
        raise ValueError("Invalid intervention filter")
    basis = leading(train[passed])
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    noise = torch.randn(basis.shape, generator=generator, dtype=torch.float64).to(
        train.device
    )
    b = basis.double()
    control = torch.linalg.qr(noise - b @ (b.T @ noise), mode="reduced").Q.float()
    if not torch.allclose(
        control.T @ basis, torch.zeros_like(control.T @ basis), atol=1e-6
    ):
        raise ValueError("Control overlaps selected directions")
    return basis, control


def fraction(axes, space):
    return ((axes @ space).square().sum(-1) / axes.square().sum(-1)).tolist()


def learn():
    import torch

    scores = torch.tensor(d.records()["scores"][: d.STEPS])
    grad = torch.load(d.BANK, map_location="cpu", weights_only=True)
    if grad.shape != (d.STEPS + d.CHECKS, 8, q.m.HIDDEN) or not torch.allclose(
        grad.norm(dim=-1), torch.ones_like(grad[..., 0])
    ):
        raise ValueError("Invalid gradient bank")
    passed = d.passes(*scores.unbind(-1)[:3])
    basis, control = spaces(grad[: d.STEPS], passed)
    return (
        basis,
        control,
        {
            "kept": int(passed.sum()),
            "energy": fraction(grad, basis),
            "control": fraction(grad, control),
        },
    )


def averages(rows):
    from statistics import mean

    for name, indices in GROUPS:
        yield name, mean(step[i] for step in rows for i in indices)


def config():
    return {
        "program": checksum(Path(__file__)),
        "donor": read(d.DONE)["digest"],
        "adapters": read(f.DONE)["digest"],
        "cut": read(f.p.DONE)["digest"],
        "input": d.config()["data"],
        "rank": RANK,
        "seed": SEED,
        "site": d.SITE,
        "ridge": f.RIDGE,
    }


def adapter(k, method):
    if k not in f.LAYOUTS or method not in ARMS:
        raise ValueError("Invalid weight file")
    return ROOT / (k + "-" + method + ".gguf")


def rotation(x, basis, control):
    # Apply the same four coordinates in a space orthogonal to the selected one.
    h = x @ basis
    return h @ basis.T, h @ control.T


def pack(engine, group, kind):
    """Stop at the last shared prefix token, including any earlier work."""
    import torch

    table = d.pairs(group, kind)
    prefixes = [None] * len(group)
    for i, p, j, t, a, b in table:
        for row, pos, label in ((i, p, a), (j, t, b)):
            x, y = group[row]
            prefixes[row] = ((x + y)[: pos + 1], [label])
    x, (rows, cols, labels) = q.pack(engine, prefixes)
    return x, rows, cols, labels, torch.tensor(table, device=x.device).T


def forward(engine, batch, delta=None):
    """Observe only pre-down inputs and the residual just after layer 20."""
    from contextlib import ExitStack

    x, rows, cols, labels, idx = batch
    layer = q.core.layers_of(engine)[d.SITE]
    inputs = []
    states = []

    def before(module, args):
        inputs.append(args[0][rows, cols].float())

    def change(module, args, result):
        h = result[0] if isinstance(result, tuple) else result
        local = h[rows, cols].float()
        states.append(local)
        if delta is not None:
            if local.shape != delta.shape:
                raise ValueError("Expected one displacement per prefix")
            h = h.clone()
            h[rows, cols] = (local + delta).to(h)
            return (h, *result[1:]) if isinstance(result, tuple) else h

    with ExitStack() as stack:
        stack.enter_context(layer.mlp.down_proj.register_forward_pre_hook(before))
        stack.enter_context(layer.register_forward_hook(change))
        last = q.core.backbone_of(engine)(
            input_ids=x, use_cache=False
        ).last_hidden_state
    logits = engine.model.lm_head(last[rows, cols]).float()
    margin = d.contrast(logits, idx).tolist()
    ok = logits.argmax(1).eq(labels)
    decisions = [
        [m, a, b]
        for m, a, b in zip(
            margin, ok[idx[0]].tolist(), ok[idx[2]].tolist(), strict=True
        )
    ]
    (features,) = inputs
    (h,) = states
    return features, h, decisions


def exchange(states, idx, basis, control):
    import torch

    i, j = idx[0], idx[2]
    out = []
    for offset in rotation(states[j] - states[i], basis, control):
        delta = torch.zeros_like(states)
        delta[i] = offset
        delta[j] = -offset
        out.append(delta)
    return out


def replay(engine, batch, states, base, edits):
    import torch

    out = {}
    for name, delta in edits.items():
        _, measured, scores = forward(engine, batch, delta)
        if not torch.equal(measured, states):
            raise ValueError("Earlier states changed")
        out[name] = scores
    if (
        forward(engine, batch, torch.zeros_like(states))[2] != base
        or forward(engine, batch)[2] != base
    ):
        raise ValueError("Intervention rollback failed")
    return out


def collect(engine, lessons, spaces, wide=None):
    inputs = []
    states = []
    result = []
    projected = {}
    n = 0
    for step, groups in enumerate(lessons):
        record = []
        extras = {}
        for group, kind in zip(groups, r.SLOTS, strict=True):
            batch = pack(engine, group, kind)
            features, h, base = forward(engine, batch)
            inputs.append(features)
            states.append(h)
            record.extend(base)
            if step >= d.STEPS:
                if wide is None:
                    offset, noise = exchange(
                        h, batch[-1], spaces[SHARED], spaces["orthogonal"]
                    )
                    word, _ = exchange(
                        h, batch[-1], spaces[TOKEN], spaces["orthogonal"]
                    )
                    edits = {SHARED: offset, "orthogonal": noise, TOKEN: word}
                else:
                    gap = wide[n : n + len(h)] - h
                    offset, noise = rotation(gap, spaces[SHARED], spaces["orthogonal"])
                    edits = {SHARED: offset, "orthogonal": noise, "full": gap}
                for key, row in replay(engine, batch, h, base, edits).items():
                    extras.setdefault(key, []).extend(row)
            n += len(h)
        result.append(record)
        for key, values in extras.items():
            projected.setdefault(key, []).append(values)
        if step in (0, 15, 31, 37):
            print(
                "Measured", step + 1, "wider" if wide is None else "compact", flush=True
            )
    import torch

    if n != (d.STEPS + d.CHECKS) * 16:
        raise ValueError("Changed lesson count")
    return torch.cat(inputs), torch.cat(states), result, projected


def add_rows(prior, a, b):
    import numpy as np

    l, z = f.f.names(d.SITE)
    x, y = prior[l], prior[z]
    if a.shape != x.shape or b.shape != y.shape or len(x) != RANK or b.shape[1] != RANK:
        raise ValueError("Not a rank-four addition")
    # Alpha 8 now divides by rank 8 here. Compensate only the four old columns.
    left = np.concatenate([x, a], 0).astype("<f2")
    right = np.concatenate([2 * y, b], 1).astype("<f2")
    if (
        not np.isfinite(left).all()
        or not np.isfinite(right).all()
        or not np.array_equal(right[:, :RANK] / 2, y)
        or not np.array_equal(left[:RANK], x)
    ):
        raise ValueError("Source product changed")
    return {**prior, l: left, z: right}


def export(gg, k, features, gap, spaces):
    import numpy as np

    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    prior = load(gg, f.path(k, f.LIVE))
    l, z = f.f.names(d.SITE)
    spaces = {**spaces, DRIFT: leading(gap)}
    files = {}
    for method in ARMS:
        basis = spaces[SHARED if method == NEGATIVE else method]
        target = gap @ basis
        a = f.solve(features, target)
        if method == NEGATIVE:
            a = -a
        mat = add_rows(prior, a.cpu().numpy(), basis.cpu().numpy())
        dest = adapter(k, method)
        save_adapter(gg, dest, mat, len(mat))
        fresh = load(gg, dest)
        if set(fresh) != set(mat) or any(
            fresh[j].tobytes() != v.tobytes() for j, v in mat.items()
        ):
            raise ValueError("Changed adapter payload")
        if any(not np.isfinite(arr).all() for arr in (fresh[l], fresh[z])):
            raise ValueError("Invalid weights")
        files[method] = checksum(dest)
    neg = load(gg, adapter(k, NEGATIVE))
    pos = load(gg, adapter(k, SHARED))
    if not np.array_equal(neg[l][RANK:], -pos[l][RANK:]) or not np.array_equal(
        neg[z], pos[z]
    ):
        raise ValueError("Unmatched opposite direction")
    return files


def validate_scores(scores):
    if len(scores) != d.CHECKS or any(
        len(step) != 8
        or any(
            not math.isfinite(m) or type(a) is not bool or type(b) is not bool
            for m, a, b in step
        )
        for step in scores
    ):
        raise ValueError("Incomplete replay")


def validate(data):
    if set(data["scores"]) != {"wide", *f.LAYOUTS} or set(data["files"]) != set(
        f.LAYOUTS
    ):
        raise ValueError("Missing cut")
    for k, records in data["scores"].items():
        if set(records) != {
            "base",
            SHARED,
            "orthogonal",
            TOKEN if k == "wide" else "full",
        }:
            raise ValueError("Missing comparison")
        for scores in records.values():
            validate_scores(scores)
    geometry = data["geometry"]
    if not RANK <= geometry["kept"] <= d.STEPS * 8:
        raise ValueError("Incomplete selection")
    for name in ("energy", "control", TOKEN):
        values = geometry[name]
        if len(values) != d.STEPS + d.CHECKS or any(
            len(step) != 8 or not all(0 <= x <= 1.00001 for x in step)
            for step in values
        ):
            raise ValueError("Invalid subspace fractions")
    for files in data["files"].values():
        if set(files) != set(ARMS) or len(set(files.values())) != len(ARMS):
            raise ValueError("Missing or repeated file")


def records(file=DONE):
    data = c.load(file, config())
    validate(data)
    if data["bytes"] != f.records()["bytes"] + 2 * EXTRA:
        raise ValueError("Unexpected storage increase")
    for k, files in data["files"].items():
        for arm, sha in files.items():
            dest = adapter(k, arm)
            if dest.stat().st_size != data["bytes"] or checksum(dest) != sha:
                raise ValueError("Changed mixed-rank adapter")
    return data


def main():
    import torch

    if DONE.exists():
        return records()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    train, held = d.lessons(True)
    if d.digest((train, held)) != cfg["input"]:
        raise ValueError("Lesson inputs changed")
    torch.set_num_threads(3)
    selected, ctrl, geometry = learn()
    gg, engine = d.load_parent()
    original = q.m.base.fingerprint(engine.model)
    rows = engine.model.lm_head.weight[list(d.u.a.TOKENS.values())].float()
    word = leading((rows * q.core.backbone_of(engine).norm.weight.float()).cpu())
    geometry[TOKEN] = fraction(
        torch.load(d.BANK, map_location="cpu", weights_only=True), word
    )
    spaces = {SHARED: selected.cuda(), "orthogonal": ctrl.cuda(), TOKEN: word.cuda()}
    wide = r.factors(gg, c.TOOL, {"widths": [q.m.WIDTH] * 26})
    with torch.no_grad(), q.fit.attach(engine, r.anchor.SITES, wide):
        _, ref, base, changes = collect(engine, train + held, spaces)
    if [[x[0] for x in group] for group in base] != [
        [row[0] for row in step] for step in d.records()["scores"]
    ]:
        raise ValueError("Original margins did not replay")
    records_by_cut = {"wide": {"base": base[d.STEPS :], **changes}}
    files = {}
    for k in f.LAYOUTS:
        if checksum(f.path(k, f.LIVE)) != f.records()["files"][f.key(k, f.LIVE)]:
            raise ValueError("Changed source factors")
        prior = r.factors(gg, f.path(k, f.LIVE), {"widths": [f.f.WIDTH] * 26})
        book = q.m.base.decode(gg, f.p.paths(k)[0], f.p.verify(k)["model"])
        with (
            torch.no_grad(),
            r.trade.b.f.apply(engine, book, [], sites=[]),
            q.fit.attach(engine, r.anchor.SITES, prior),
        ):
            features, h, base, changes = collect(engine, train + held, spaces, ref)
        records_by_cut[k] = {"base": base[d.STEPS :], **changes}
        n = d.STEPS * 16
        files[k] = export(gg, k, features[:n], ref[:n] - h[:n], spaces)
        if q.m.base.fingerprint(engine.model) != original:
            raise ValueError("Wider parameters not restored")
    data = {
        "scores": records_by_cut,
        "files": files,
        "geometry": geometry,
        "bytes": adapter(f.LAYOUTS[0], SHARED).stat().st_size,
    }
    c.save(DONE, cfg, data, records)


def job():
    from campaign import Work

    return Work(
        "shared-swap", DONE, ("./torch-run", "dense_shared.py"), (d.DONE, f.DONE)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main()
