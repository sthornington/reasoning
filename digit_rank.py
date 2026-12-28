"""Factor the layer-21 correction trained on paired activations, then test actual weight edits."""

import digit_align as a
from inquiry import write
from skills_probe import digest
from width_study import read

f, s, b, r, c = a.f, a.s, a.b, a.r, a.c
DONE = f.ROOT / "input-rank.json"
RANKS = (1, 8, 32, 128)
SIDES = ("small", "wide")
LABELS = {
    "unaltered": "Original",
    "gate": "Gate only",
    "up": "Up only",
    "matched": "Both",
    "shuffled": "Both shuffled",
    **{f"r{k}": f"Rank {k}" for k in RANKS},
    "rest": "Outside top eight",
    "null": "Rank 8 shuffled",
}


def config():
    return {
        "version": 1,
        "repeat": digest(a.checked(True)),
        "source": a.config(True),
        "ranks": list(RANKS),
        "arms": list(LABELS),
    }


def directions(x, d, k):
    import torch

    if d.shape != (x.shape[1], x.shape[1]) or not 0 < k <= min(x.shape):
        raise ValueError("Invalid response dimensions")
    response = x.detach().cpu().double() @ d.detach().cpu().double()
    if not torch.isfinite(response).all() or response.norm() == 0:
        raise ValueError("Invalid correction")
    _, singular, vt = torch.linalg.svd(response, full_matrices=False)
    energy = singular.square()
    return vt[:k].T.contiguous().to(d), (energy.cumsum(0) / energy.sum())[:k].tolist()


def low_rank(weights, d, v):
    import torch

    if d.ndim != 2 or d.shape[0] != d.shape[1] or len(v) != len(d) or v.ndim != 2:
        raise ValueError("Wrong direction shape")
    torch.testing.assert_close(
        v.T @ v,
        torch.eye(v.shape[1], device=v.device, dtype=v.dtype),
        atol=2e-5,
        rtol=2e-5,
    )
    left = d @ v
    projected = left @ v.T
    result = []
    for w in weights[:2]:
        right = w.float() @ v
        update = right @ left.T
        torch.testing.assert_close(
            update, w.float() @ projected.T, atol=2e-5, rtol=2e-4
        )
        z = (w.float() + update).to(w)
        if not torch.isfinite(z).all():
            raise ValueError("Invalid factorized projection")
        result.append(z)
    return *result, weights[2]


def variants(weights, d, shuffled, v, perm):
    fitted = a.fold(weights, d)
    yield "unaltered", weights
    yield "gate", (fitted[0], weights[1], weights[2])
    yield "up", (weights[0], fitted[1], weights[2])
    yield "matched", fitted
    yield "shuffled", a.fold(weights, shuffled)
    for k in RANKS:
        yield f"r{k}", low_rank(weights, d, v[:, :k])
    top = v[:, :8]
    yield "rest", a.fold(weights, d - (d @ top) @ top.T)
    yield "null", low_rank(weights, shuffled, perm)


def validate(data, reference):
    energy = data["energy"]
    seq = [energy[f"r{k}"] for k in RANKS]
    if (
        not all(0 <= x <= 1.000001 for x in [*seq, energy["null"]])
        or seq != sorted(seq)
        or set(energy) != {f"r{k}" for k in RANKS} | {"null"}
    ):
        raise ValueError("Invalid spectrum")
    for side in SIDES:
        if set(data[side]) != set(LABELS):
            raise ValueError("Missing rank intervention")
        for key, rec in data[side].items():
            a.validate_score(rec)
            if key in a.ARMS and rec != reference[side][key]:
                raise ValueError("Different alignment repeat")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed rank comparison")
    validate(doc["data"], a.checked(True))
    return doc["data"]


def run():
    import torch

    cfg = config()
    parent = cfg["source"]["reference"]
    questions = a.panel(True)
    with torch.no_grad(), s.card_focus.deployed(s.n.SOURCE) as (engine, lib):
        rows = f.material(engine.tok, questions)
        if digest(rows) != cfg["source"]["tokens"]:
            raise ValueError("Different tokens")
        wide = c.retain(engine)[a.I]
        adapters = b.donor(lib)
        with s.d.install(engine, adapters):
            y, _, _ = a.states(engine, rows[:400])
        donor = adapters[a.I]
    del engine, adapters
    torch.cuda.empty_cache()
    test = rows[400:]
    data = {}
    with torch.no_grad(), b.narrow(parent["origin"]) as (engine, lib):
        if f.material(engine.tok, questions) != rows:
            raise ValueError("Different recipient")
        old = b.load_adapter(lib, r.n.path(r.PARENT), parent["parent"], b.fold.WIDTH)
        with s.d.install(engine, old):
            x, anchors, _ = a.states(engine, rows[:400])
        delta = a.correction(x, y, anchors)
        shuffled = a.correction(x, y[a.shuffled()], anchors)
        v, energy = directions(x, delta, max(RANKS))
        perm, null = directions(x, shuffled, 8)
        data["energy"] = {f"r{k}": energy[k - 1] for k in RANKS} | {"null": null[-1]}
        layer = s.n.base.core.layers_of(engine)[a.I]
        narrow = c.retain(engine)[a.I]
        try:
            for side, weights in zip(SIDES, (narrow, wide), strict=True):
                active = list(old)
                if side == "wide":
                    active[a.I] = donor
                data[side] = {}
                for mode, chosen in variants(weights, delta, shuffled, v, perm):
                    s.n.base.core.assign(layer, chosen)
                    with s.d.install(engine, active):
                        result = c.decisions(engine, test)
                    data[side][mode] = result
                    print(side, mode, result["full"], flush=True)
        finally:
            s.n.base.core.assign(layer, narrow)
        with s.d.install(engine, old):
            if c.decisions(engine, test) != data["small"]["unaltered"]:
                raise ValueError("Failed rollback")
    validate(data, a.checked(True))
    if cfg != config():
        raise ValueError("Source changed")
    write(DONE, {"config": cfg, "digest": digest(data), "data": data})
    checked()


def report():
    if not DONE.is_file():
        return []
    from digit_report import row, totals

    data = checked()
    lines = [
        "## How many directions does the input correction need?",
        "",
        "We [tested each branch and several ranks](ACTIVATIONS.md#can-a-low-rank-update-drive-the-two-branches-at-layer-21) on the 400 input correction repeat cases. All prompts supply the calculation and earlier answer digits. Every change is merged into the gate and up weights unless a single branch is specified. These are development results in memory. Merging leaves the base size unchanged within a width.",
        "",
        "Energy is the fraction of the squared training response retained in the fitted directions, measured before applying the weight change. The shuffled control uses its own spectrum. The final columns count complete pairs. We verified the original reference scores at both widths and restored the smaller model after the test.",
        "",
        "| Edit | Energy | Narrow /400 | Wider /400 | Narrow /200 | Wider /200 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in LABELS.items():
        fraction = data["energy"].get(key)
        if key == "rest":
            fraction = 1 - data["energy"]["r8"]
        n, w = [totals(data[side][key]["full"]) for side in SIDES]
        lines.append(
            row(
                label,
                "–" if fraction is None else f"{fraction:.2%}",
                n[0],
                w[0],
                n[1],
                w[1],
            )
        )
    lines.append("")
    for side, title in zip(SIDES, ("Narrow", "Wider"), strict=True):
        u, g, h, m = (
            totals(data[side][k]["full"])[0]
            for k in ("unaltered", "gate", "up", "matched")
        )
        lines.append(
            f"{title} block interaction between the gate and up edits was {m + u - g - h:+d} correct digits. The joint change was {m - u:+d} against individual changes of {g - u:+d} and {h - u:+d}."
        )
        lines.append("")
    return lines


def job():
    from campaign import Work

    return Work("digit-rank", DONE, ("./torch-run", "digit_rank.py"), (a.REPEAT,))


if __name__ == "__main__":
    run()
