"""Write a work-start preference through the existing input rows of Self."""

import math
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean

import dense_count_rule as g
import dense_finish_site as f
import dense_opening as m
from binding_portable import checksum
from skills_probe import digest
from width_study import read

z, q, t = f.z, f.q, m.t
ROOT = m.ROOT / "write"
PLAN, DONE = (ROOT / name for name in ("locked.json", "probe.json"))
PROTECT, PLAIN = ARMS = ("protected", "plain")
MULTIPLIERS = (0.5, 1.0, 2.0, 4.0)
SPLITS = {"deductions": 128, "rules": 224, "middle": 64, "end": 64, "tools": 64}


def path(arm):
    if arm not in ARMS:
        raise ValueError("Wrong change")
    return ROOT / (arm + ".gguf")


def fit_inputs(token):
    ids = [r[0] for r in t.study()[1][: t.N]]
    aux = f.s.c.d.inputs()
    protect = (
        [x[:-1] for x in ids]
        + [x + [token] for x in ids]
        + [x + z.END for x in ids]
        + aux[128:512]
    )
    if (
        len(ids) != 96
        or len(protect) != 672
        or set(map(tuple, ids)) & set(map(tuple, protect))
    ):
        raise ValueError("Bad separation")
    return ids, protect


def held(token):
    ids, guard = fit_inputs(token)
    aux = f.s.c.d.inputs()
    groups = {
        "deductions": [r[0] for r in t.study()[1][t.N :]],
        "rules": g.study()[1],
        "middle": aux[576:640],
        "end": aux[640:704],
        "tools": aux[704:],
    }
    test = [item for group in groups.values() for item in group]
    if (
        {k: len(x) for k, x in groups.items()} != SPLITS
        or len(set(map(tuple, test))) != len(test)
        or set(map(tuple, test)) & set(map(tuple, ids + guard))
        or max(map(len, test)) > 512
    ):
        raise ValueError("Overlapping or oversized replication")
    return groups


def config():
    return {
        "driver": checksum(Path(__file__)),
        "source": f.config(),
        "collector": checksum(Path(f.__file__)),
        "opening": read(m.DONE)["digest"],
        "samples": digest(fit_inputs(m.checked()["tokens"][1])),
        "rules": read(g.INPUTS)["digest"],
    }


def odds(logits, token):
    import torch

    keep = logits[:, token]
    other = torch.cat([logits[:, :token], logits[:, token + 1 :]], dim=1)
    return keep - torch.logsumexp(other, dim=1)


def observe(engine, batch, token=None):
    """With adapters attached, measure final-position fields before residual addition."""
    import torch

    pos = tuple(batch[1][:2])
    keys, fields = [], []

    def record(module, args, out):
        keys.append(args[0][pos].detach().float())
        if token is not None:
            fields.append(out.requires_grad_(True))

    with ExitStack() as hooks:
        for i in f.SITES:
            down = q.core.layers_of(engine)[i].mlp.down_proj
            hooks.enter_context(down.register_forward_hook(record))
        scores = q.forward(engine, batch)
        if len(keys) != len(f.SITES):
            raise ValueError("Missed adapter")
        if token is None:
            return keys
        targets = odds(scores, token)
        gradients = torch.autograd.grad(targets.sum(), fields)
        return keys, [d[pos].float() for d in gradients], targets.detach()


def strip(x, protect):
    import torch

    p = torch.nn.functional.normalize(protect, dim=1)
    gram = p @ p.T
    gram.diagonal().add_(0.001)
    return x - torch.linalg.solve(gram, p @ x.T).T @ p


def solve(keys, grads, gaps):
    """Input row correction in orthonormal output coordinates, jointly over sites."""
    import torch

    kernel = sum((x @ x.T) * (v @ v.T) for x, v in zip(keys, grads, strict=True))
    if not torch.isfinite(kernel).all() or kernel.diagonal().mean() <= 0:
        raise ValueError("No controllable response")
    kernel.diagonal().add_(0.01 * kernel.diagonal().mean())
    alpha = torch.linalg.solve(kernel, gaps)
    return [(v * alpha[:, None]).T @ x for x, v in zip(keys, grads, strict=True)]


def matched(params, keys, derivatives, guards, scores):
    import torch

    qr = [torch.linalg.qr(2 * b.float(), mode="reduced") for _, b in params]
    v = [d @ u for d, (u, _) in zip(derivatives, qr, strict=True)]
    cleaned = [strip(x, g) for x, g in zip(keys, guards, strict=True)]
    gaps = (2 - scores).clamp_min(0)
    chosen = solve(cleaned, v, gaps)
    plain = solve(keys, v, gaps)
    out = {k: [] for k in ARMS}
    for good, control, (_, r) in zip(chosen, plain, qr, strict=True):
        if not (0 < good.norm() < math.inf and 0 < control.norm() < math.inf):
            raise ValueError("Degenerate edit")
        for arm, change in zip(
            ARMS, (good, control * (good.norm() / control.norm())), strict=True
        ):
            out[arm].append(torch.linalg.solve_triangular(r, change, upper=True))
    return out


def directions(engine, params, ids, guards, token):
    import torch

    def group(parts):
        return [torch.cat(vals) for vals in zip(*parts, strict=True)]

    with q.fit.attach(engine, f.SITES, params):
        with torch.enable_grad():
            samples = [
                observe(engine, batch, token) for batch in f.batches(engine, ids)
            ]
        keys, derivatives, scores = zip(*samples, strict=True)
        protect = [observe(engine, batch) for batch in f.batches(engine, guards)]
    return matched(
        params, group(keys), group(derivatives), group(protect), torch.cat(scores)
    )


def update(params, change, scale):
    return [
        ((a.float() + scale * shift).to(a), b)
        for (a, b), shift in zip(params, change, strict=True)
    ]


def norm(params, test):
    values = []
    for (a, b), (x, y) in zip(params, test, strict=True):
        import torch

        if not torch.equal(b, y):
            raise ValueError("Changed output factor")
        diff = (a.float() - x.float()).double()
        mat = b.double()
        values.append(2 * ((diff @ diff.T) * (mat.T @ mat)).sum().sqrt().item())
    return values


def pick(hits):
    if len(hits) != len(MULTIPLIERS) or not all(
        type(v) is int and 0 <= v <= 96 for v in hits
    ):
        raise ValueError("Invalid scale screen")
    return MULTIPLIERS[max(range(len(hits)), key=lambda i: min(90, hits[i]))]


def predict(engine, params, data, token, other=None, mode=f.BOTH):
    """Keep token choices and log odds private. Compare positional interventions."""

    def patch(pair, changed):
        def hook(module, args, out):
            a, b = (q.fit.down_lora.adapter(args[0], *p) for p in (pair, changed))
            return f.apply_at(out, a, b, tuple(batch[1][:2]), mode)

        return hook

    result = []
    with ExitStack() as stack:
        if other is None:
            stack.enter_context(q.fit.attach(engine, f.SITES, params))
        else:
            for i, pair, edit in zip(f.SITES, params, other, strict=True):
                down = q.core.layers_of(engine)[i].mlp.down_proj
                stack.enter_context(down.register_forward_hook(patch(pair, edit)))
        for batch in data:
            scores = q.forward(engine, batch)
            result.extend(
                [k, v]
                for k, v in zip(
                    scores.argmax(1).tolist(), odds(scores, token).tolist(), strict=True
                )
            )
    return result


def planned(file=PLAN):
    doc = t.c.load(file, config())
    if doc["scale"] != pick(doc["grid"]) or set(doc["files"]) != set(ARMS):
        raise ValueError("Changed choices")
    for arm in ARMS:
        item = doc["files"][arm]
        if (
            checksum(path(arm)) != item["adapter"]
            or path(arm).stat().st_size != z.adapter(z.SELF).stat().st_size
            or not 0 <= item["fit"] <= 96
            or len(item["norms"]) != len(f.SITES)
            or not all(0 < x < math.inf for x in item["norms"])
        ):
            raise ValueError("Invalid same-size reconstruction")
    a, b = (doc["files"][arm] for arm in ARMS)
    if (
        a["fit"] != doc["grid"][MULTIPLIERS.index(doc["scale"])]
        or a["adapter"] == b["adapter"]
        or any(
            abs(x / y - 1) > 0.025 for x, y in zip(a["norms"], b["norms"], strict=True)
        )
    ):
        raise ValueError("Unmatched control")
    return doc


def fit(gg, engine, params, token):
    import torch

    cfg = config()
    ids, guards = fit_inputs(token)
    data = f.batches(engine, ids)
    edits = directions(engine, params, ids, guards, token)

    def replay(weights):
        return predict(engine, weights, data, token)

    def hits(traces):
        return sum(x[0] == token for x in traces)

    before = replay(params)
    grid = [
        hits(replay(update(params, edits[PROTECT], scale))) for scale in MULTIPLIERS
    ]
    scale = pick(grid)
    print("Opening calibration", hits(before), grid, "scale", scale, flush=True)
    files = {}
    for arm in ARMS:
        weights = update(params, edits[arm], scale)
        expected = replay(weights)
        stored = q.fit.down_lora.export(gg, path(arm), weights, layers=f.SITES, alpha=8)
        if not all(
            torch.equal(x, y)
            for a, b in zip(weights, stored, strict=True)
            for x, y in zip(a, b, strict=True)
        ):
            raise ValueError("Factors changed during export")
        f.replay(expected, replay(stored))
        files[arm] = {
            "fit": hits(expected),
            "adapter": checksum(path(arm)),
            "norms": norm(params, stored),
        }
    f.replay(before, replay(params))
    t.c.save(
        PLAN,
        cfg,
        {"original": hits(before), "grid": grid, "scale": scale, "files": files},
        planned,
    )


def summary(original, test, token):
    matched = list(zip(original, test, strict=True))
    gain = sum(a[0] != token and b[0] == token for a, b in matched)
    loss = sum(a[0] == token and b[0] != token for a, b in matched)
    return [
        sum(a[0] == token for a in original),
        sum(b[0] == token for b in test),
        gain,
        loss,
        sum(a[0] != b[0] for a, b in matched),
        fmean(b[1] - a[1] for a, b in matched),
    ]


def conditions(k):
    return f.MODES if k in ("deductions", "rules") else (f.BOTH,)


def check_rows(data):
    if set(data) != set(SPLITS):
        raise ValueError("Missing split")
    for k, n in SPLITS.items():
        if set(data[k]) != set(ARMS):
            raise ValueError("Missing arm")
        before = set()
        for arm in ARMS:
            scores = data[k][arm]
            if set(scores) != set(conditions(k)):
                raise ValueError("Missing intervention")
            for a, b, gain, loss, flips, shift in scores.values():
                before.add(a)
                if (
                    not all(
                        type(x) is int and 0 <= x <= n
                        for x in (a, b, gain, loss, flips)
                    )
                    or a + gain - loss != b
                    or loss > a
                    or gain > n - a
                    or not gain + loss <= flips <= n - a + loss
                    or not math.isfinite(shift)
                ):
                    raise ValueError("Invalid changes")
        if len(before) != 1:
            raise ValueError("Baseline changed")


def held_config():
    return {**config(), "plan": read(PLAN)["digest"]}


def checked(file=DONE):
    planned()
    doc = t.c.load(file, held_config())
    check_rows(doc)
    return doc


def load(gg, path):
    return z.r.factors(gg, path, {"widths": [t.b.t.a.sizes(t.K)] * 26})


def run():
    import torch

    if DONE.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    z.fitted()
    token = m.checked()["tokens"][1]
    gg, engine, _ = z.load()
    params = load(gg, z.adapter(z.SELF))
    before = q.m.base.fingerprint(engine.model)
    records = {}
    with torch.no_grad():
        if not PLAN.exists():
            fit(gg, engine, params, token)
        planned()
        cfg = held_config()
        edits = {arm: load(gg, path(arm)) for arm in ARMS}
        for k, ids in held(token).items():
            data = f.batches(engine, ids)
            baseline = predict(engine, params, data, token)
            records[k] = {}
            for arm, weights in edits.items():
                out = {}
                for mode in conditions(k):
                    trial = predict(engine, params, data, token, weights, mode)
                    if mode == f.BOTH:
                        f.replay(trial, predict(engine, weights, data, token))
                    out[mode] = summary(baseline, trial, token)
                records[k][arm] = out
            f.replay(baseline, predict(engine, params, data, token))
            print(
                "Verified", k, *(v[f.BOTH][1] for v in records[k].values()), flush=True
            )
    if before != q.m.base.fingerprint(engine.model):
        raise ValueError("Changed frozen parameters")
    t.c.save(DONE, cfg, records, checked)


def job():
    from campaign import Work

    return Work(
        "start-write",
        DONE,
        ("./torch-run", "dense_start_write.py"),
        (z.READY, m.DONE, g.INPUTS, f.s.c.d.FIT),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
