"""Sort a rank-four output space by activity and reuse the quietest slot."""

import math
from pathlib import Path

import dense_start_write as w
from binding_portable import checksum
from width_study import read

q, f, z, t = w.q, w.f, w.z, w.t
ROOT = w.m.ROOT / "turn"
PLAN, DONE = (ROOT / name for name in ("choice.json", "checked.json"))
NEW, OLD, DROP = ARMS = ("rotated", "projected", "removed")


def path(arm):
    if arm not in ARMS:
        raise ValueError("Invalid slot")
    return ROOT / (arm + ".gguf")


def config():
    return {
        "driver": checksum(Path(__file__)),
        "data": w.config(),
        "start": read(w.DONE)["digest"],
        "site": f.SITES[-1],
    }


def organize(pair, guards):
    import torch

    a, b = pair
    if len(a) != 4 or b.shape[1] != 4 or guards.shape[1] != a.shape[1]:
        raise ValueError("Different adapter")
    basis, r = torch.linalg.qr(b.double(), mode="reduced")
    coeff = r @ a.double()
    _, s, v = torch.linalg.svd(guards.double() @ coeff.T, full_matrices=False)
    if not (s.isfinite().all() and s[0] > 0):
        raise ValueError("No protected activity")
    columns = basis @ v.T
    ordered = v @ coeff
    return ordered.float(), columns.float(), (s.square() / s.square().sum()).tolist()


def remove(pair, guards):
    a, b, energy = organize(pair, guards)
    cut = a.clone()
    cut[-1].zero_()
    return (cut.to(pair[0]), b.to(pair[1])), a[-1], b, energy


def axes(gradients, basis):
    mean = gradients.mean(0)
    projected = basis @ (basis.T @ mean)
    if not (0 < projected.norm() and mean.isfinite().all()):
        raise ValueError("Invalid projection")
    return (
        mean / mean.norm(),
        projected / projected.norm(),
        float(projected.norm() / mean.norm()),
    )


def row(keys, guards, gradients, removed, axis, scores):
    unit = removed / removed.norm()

    def residual(x):
        return x - (x @ unit)[:, None] * unit

    cleaned = residual(w.strip(residual(keys), residual(guards)))
    solution = w.solve(
        [cleaned], [(gradients @ axis)[:, None]], (2 - scores).clamp_min(0)
    )[0][0]
    if (
        not (0 < solution.norm() < math.inf)
        or (solution @ unit).abs() > 1e-4 * solution.norm()
    ):
        raise ValueError("Input is not orthogonal to omitted row")
    return solution


def insert(cut, right, left, scale):
    a, b = (x.clone() for x in cut)
    if a[-1].count_nonzero():
        raise ValueError("Occupied slot")
    magnitude = (0.5 * scale * right.norm()).sqrt()
    a[-1] = right * (magnitude / right.norm())
    b[:, -1] = left * magnitude
    return a, b


def collect(engine, params, ids, token=None):
    import torch

    features, grads, logits = [], [], []

    def capture(module, args, out):
        pos = tuple(batch[1][:2])
        features.append(args[0][pos].detach().float())
        if token is not None:
            fields.append(out.requires_grad_(True))

    down = q.core.layers_of(engine)[f.SITES[-1]].mlp.down_proj
    with q.fit.attach(engine, f.SITES, params), down.register_forward_hook(capture):
        for batch in f.batches(engine, ids):
            fields = []
            with torch.set_grad_enabled(token is not None):
                scores = q.forward(engine, batch)
                if token is not None:
                    gaps = w.odds(scores, token)
                    (grad,) = torch.autograd.grad(gaps.sum(), fields)
                    grads.append(grad[tuple(batch[1][:2])].float())
                    logits.append(gaps.detach())
    x = torch.cat(features)
    if len(x) != len(ids):
        raise ValueError("Bad activation capture")
    return x if token is None else (x, torch.cat(grads), torch.cat(logits))


def planned(file=PLAN):
    plan = t.c.load(file, config())
    fractions = plan["energy"]
    if (
        len(fractions) != 4
        or sorted(fractions, reverse=True) != fractions
        or fractions[-1] < 0
        or not math.isclose(sum(fractions), 1)
        or not 0 < plan["fraction"] <= 1.0001
        or plan["scale"] != w.pick(plan["grid"])
        or set(plan["files"]) != set(ARMS)
    ):
        raise ValueError("Invalid rank or scale")
    for arm, item in plan["files"].items():
        if (
            checksum(path(arm)) != item["adapter"]
            or path(arm).stat().st_size != z.adapter(z.SELF).stat().st_size
            or not 0 <= item["hits"] <= 96
            or not 0 < item["change"] < math.inf
        ):
            raise ValueError("Invalid edited adapter")
    a, b, c = (plan["files"][arm] for arm in ARMS)
    if (
        len({x["adapter"] for x in (a, b, c)}) != 3
        or not math.isclose(a["slot"], b["slot"], rel_tol=0.002)
        or not math.isclose(a["change"], b["change"], rel_tol=0.01)
        or not 0 < a["slot"] < math.inf
        or c["slot"] != 0
        or a["hits"] != plan["grid"][w.MULTIPLIERS.index(plan["scale"])]
    ):
        raise ValueError("Unmatched weight changes")
    return plan


def fit(gg, engine, params, token):
    import torch

    cfg = config()
    ids, guard = w.fit_inputs(token)
    data = f.batches(engine, ids)
    guards = collect(engine, params, guard)
    cut, omitted, basis, energy = remove(params[-1], guards)
    base = [*params[:-1], cut]
    x, grad, targets = collect(engine, base, ids, token)
    preferred, restricted, fraction = axes(grad, basis)
    key = row(x, guards, grad, omitted, preferred, targets)

    def candidate(axis, scale):
        return [*params[:-1], insert(cut, key, axis, scale)]

    def predict(weights):
        return w.predict(engine, weights, data, token)

    def hits(records):
        return sum(i == token for i, _ in records)

    before = predict(params)
    grid = [hits(predict(candidate(preferred, k))) for k in w.MULTIPLIERS]
    scale = w.pick(grid)
    print(
        "Energy fractions",
        energy,
        "gradient projection",
        fraction,
        "calibration",
        grid,
        flush=True,
    )
    files = {}
    for arm, weights in zip(
        ARMS,
        (candidate(preferred, scale), candidate(restricted, scale), base),
        strict=True,
    ):
        expected = predict(weights)
        saved = q.fit.down_lora.export(gg, path(arm), weights, layers=f.SITES, alpha=8)
        if not all(
            torch.equal(a, b)
            for left, right in zip(saved, weights, strict=True)
            for a, b in zip(left, right, strict=True)
        ):
            raise ValueError("Changed on disk")
        f.replay(expected, predict(saved))
        a, b = saved[-1]
        files[arm] = {
            "adapter": checksum(path(arm)),
            "change": f.strength(params[-1], saved[-1]),
            "slot": float(2 * a[-1].double().norm() * b[:, -1].double().norm()),
            "hits": hits(expected),
        }
    f.replay(before, predict(params))
    t.c.save(
        PLAN,
        cfg,
        {
            "files": files,
            "grid": grid,
            "scale": scale,
            "energy": energy,
            "fraction": fraction,
        },
        planned,
    )


def verify(records):
    if set(records) != set(w.SPLITS):
        raise ValueError("Missing histories")
    for name, count in w.SPLITS.items():
        if set(records[name]) != set(ARMS):
            raise ValueError("Missing edit")
        starts = set()
        for arm, (old, new, plus, minus, changed, delta, vs_drop) in records[
            name
        ].items():
            starts.add(old)
            if (
                not all(
                    type(x) is int and 0 <= x <= count
                    for x in (old, new, plus, minus, changed, vs_drop)
                )
                or plus > count - old
                or minus > old
                or old + plus - minus != new
                or not plus + minus <= changed <= count - old + minus
                or arm == DROP
                and vs_drop
                or not math.isfinite(delta)
            ):
                raise ValueError("Invalid choices")
            removed = records[name][DROP]
            if (
                not abs(new - removed[1]) <= vs_drop
                or abs(changed - removed[4]) > vs_drop
            ):
                raise ValueError("Invalid removal comparison")
        if len(starts) != 1:
            raise ValueError("Changed reference")


def held_config():
    return {**config(), "plan": read(PLAN)["digest"]}


def checked(file=DONE):
    planned()
    data = t.c.load(file, held_config())
    verify(data)
    return data


def run():
    import torch

    if DONE.exists():
        return checked()
    w.checked()
    if f.SITES[-1] != 25:
        raise ValueError("Expected terminal feed-forward layer")
    ROOT.mkdir(parents=True, exist_ok=True)
    token = w.m.checked()["tokens"][1]
    gg, engine, _ = z.load()
    params = w.load(gg, z.adapter(z.SELF))
    before = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        if not PLAN.exists():
            fit(gg, engine, params, token)
        planned()
        cfg = held_config()
        edits = {k: w.load(gg, path(k)) for k in ARMS}
        data = {}
        for name, ids in w.held(token).items():
            batches = f.batches(engine, ids)
            original = w.predict(engine, params, batches, token)
            ref = w.predict(engine, edits[DROP], batches, token)
            result = {}
            for arm, weights in edits.items():
                actual = (
                    ref if arm == DROP else w.predict(engine, weights, batches, token)
                )
                if arm != DROP and name in ("rules", "deductions"):
                    for mode, expected in ((f.LAST, actual), (f.PAST, ref)):
                        f.replay(
                            expected,
                            w.predict(
                                engine, edits[DROP], batches, token, weights, mode
                            ),
                        )
                result[arm] = [
                    *w.summary(original, actual, token),
                    w.summary(ref, actual, token)[4],
                ]
            f.replay(original, w.predict(engine, params, batches, token))
            data[name] = result
            print("Verified", name, *(r[1] for r in result.values()), flush=True)
    if q.m.base.fingerprint(engine.model) != before:
        raise ValueError("Base changed")
    t.c.save(DONE, cfg, data, checked)


def job():
    from campaign import Work

    return Work("opening-rotate", DONE, ("./torch-run", "dense_turn.py"), (w.DONE,))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
