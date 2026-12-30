"""Test immediate answer availability, subspace width and spatial support separately."""

import math
from pathlib import Path

import dense_partial_probe as d
from binding_portable import checksum
from width_study import read

t, z, q = d.t, d.z, d.q
DONE = z.ROOT / "span.json"
ARMS = (z.START, z.SWAP)
SPAN = 24
OBSERVED = ("recipient", "actual prompt", "learned")
EDITS = (
    ("mark", 1, False),
    ("mark random", 1, True),
    ("window", SPAN, False),
    ("window random", SPAN, True),
)
POLICIES = (*OBSERVED, *(r[0] for r in EDITS))


def config():
    return {
        "driver": checksum(Path(__file__)),
        "reference": read(d.DONE)["digest"],
        "study": d.config(),
    }


def boundaries(rows, goals, donors):
    positions = [pos for _, pos, _ in rows]
    if (
        len(rows) != 6
        or sorted(goals) != list(range(6))
        or sorted(donors) != list(range(6))
    ):
        raise ValueError("Incomplete exchange")
    for j, (g, k) in enumerate(zip(goals, donors, strict=True)):
        x, n, _ = rows[j]
        a, b, _ = rows[k]
        if (
            n + 1 - SPAN < x.index(18) + 2
            or x[n] != a[b]
            or x[n + 1 - SPAN : n + 1] == a[b + 1 - SPAN : b + 1]
            or a[: b + 1] + x[n + 1 :] != rows[g][0]
            or rows[k][-1] == rows[g][-1]
        ):
            raise ValueError("Unmatched prompt or outcome")
    return positions


def transfer(h, positions, donors, width, noise=None):
    import torch

    if width not in (1, SPAN) or h.size(0) != 12:
        raise ValueError("Unexpected span")
    loc = torch.as_tensor(positions, device=h.device)[:, None] - torch.arange(
        width, device=h.device
    )
    src = torch.as_tensor(donors, device=h.device)
    dst = torch.arange(6, 12, device=h.device)[:, None]
    original = h[dst, loc].float()
    replacement = h[src[:, None], loc[src]].float()
    delta = replacement - original
    magnitude = delta.norm(dim=-1, keepdim=True)
    if noise is not None:
        replacement = (
            original
            + torch.nn.functional.normalize(noise[:, :width], dim=-1) * magnitude
        )
        if not torch.allclose(
            magnitude,
            (replacement - original).norm(dim=-1, keepdim=True),
            rtol=1e-5,
            atol=1e-5,
        ):
            raise ValueError("Control changed size")
    result = h.clone()
    result[dst, loc] = replacement.to(h.dtype)
    # Compare the entire vector, avoiding any dependence on the reduction
    # order of a norm computed over different batch shapes.
    return result, delta[:, 0, :].contiguous()


def one_batch(engine, rows, axes, direction, seed):
    import torch

    goals, donors = z.design(direction, z.SWAP)
    positions = boundaries(rows, goals, donors)
    valid = [True] * 6
    batch = q.pack(engine, z.pairs(rows, goals, valid)[0])
    x, (owner, cols, labels) = batch
    for i, (ids, pos, _) in enumerate(rows):
        if (
            x[i, : pos + 1].tolist() != ids[: pos + 1]
            or x[i + 6, : pos + 1].tolist() != ids[: pos + 1]
        ):
            raise ValueError("Unexpected padding or token")
    base = q.forward(engine, batch)
    projected, _, _, shift = z.forward(engine, rows, axes, goals, donors, valid)

    def evaluate(scores, indices=owner):
        if not torch.equal(base[owner < 6], scores[owner < 6]):
            raise ValueError("Donor changed")
        return d.trials((scores, (indices, cols, labels), None, None))

    natural = evaluate(base, (owner + 6) % 12)
    outcomes = [evaluate(base), [natural[i] for i in goals], evaluate(projected)]
    rng = torch.Generator(device=axes.device).manual_seed(seed)
    noise = torch.randn((6, SPAN, axes.size(0)), generator=rng, device=axes.device)
    layer = q.core.layers_of(engine)[t.BLOCK]
    marks = []

    def apply(width, sham):
        def hook(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            patched, mark = transfer(
                h, positions, donors, width, noise if sham else None
            )
            marks.append(mark)
            return (patched, *out[1:]) if isinstance(out, tuple) else patched

        with layer.register_forward_hook(hook):
            return q.forward(engine, batch)

    for _, width, sham in EDITS:
        outcomes.append(evaluate(apply(width, sham)))
    if len(marks) != len(EDITS):
        raise ValueError("Unexpected hook count")
    if any(not torch.equal(v, marks[0]) for v in marks):
        raise ValueError("Boundary vectors changed between interventions")
    if not torch.equal(base, q.forward(engine, batch)):
        raise ValueError("Rollback changed predictions")
    for j, g in enumerate(goals):
        yield (
            d.category(j, g),
            [
                float(shift[j].square().sum()),
                float(marks[0][j].square().sum()),
                [r[j] for r in outcomes],
            ],
        )


def assess(engine, params, axes, held):
    import torch

    z.validate_basis(axes)
    results = {split: {category: [] for category in d.CATEGORIES} for split in d.SPLITS}
    with torch.no_grad(), q.fit.attach(engine, z.r.anchor.SITES, params):
        for start in range(0, len(held), 6):
            for direction in (1, -1):
                for kind, data in one_batch(
                    engine,
                    held[start : start + 6],
                    axes,
                    direction,
                    z.SEED + 8221 + start + direction,
                ):
                    results[d.SPLITS[start // 48]][kind].append(data)
    return results


def check_records(rows, prior):
    if len(rows) != 32:
        raise ValueError("Incomplete group")
    for (u, v, results), old in zip(rows, prior, strict=True):
        if (
            not 0 <= u <= v * 1.0001 < math.inf
            or len(results) != len(POLICIES)
            or any(
                not 0 <= n < math.inf or type(solved) is not bool
                for n, solved in results
            )
        ):
            raise ValueError("Invalid outcomes")
        for j, i in ((0, 0), (2, 1)):
            if results[j][1] != old[i][1] or not math.isclose(
                results[j][0], old[i][0], abs_tol=1e-4, rel_tol=1e-5
            ):
                raise ValueError("Different replay")


def checked(file=DONE):
    data = t.c.load(file, config())
    prior = d.checked()
    if set(data) != set(ARMS):
        raise ValueError("Missing model")
    for arm in ARMS:
        if set(data[arm]) != set(d.SPLITS):
            raise ValueError("Missing split")
        for split, rules in data[arm].items():
            if set(rules) != set(d.CATEGORIES):
                raise ValueError("Missing control")
            for kind, rows in rules.items():
                check_records(rows, prior[arm][split][kind])
    return data


def run():
    import torch

    if DONE.exists():
        return checked()
    cfg = config()
    files = z.fitted()["files"]
    prior = d.checked()
    held = t.study()[1][t.N : 192]
    gg, engine, base = z.load()
    origin = q.m.base.fingerprint(engine.model)
    axes = torch.load(z.basis(z.SWAP), map_location="cuda", weights_only=True)
    result = {}
    for arm in ARMS:
        params = (
            base
            if arm == z.START
            else z.r.factors(gg, z.adapter(arm), {"widths": [t.b.t.a.sizes(t.K)] * 26})
        )
        result[arm] = assess(engine, params, axes, held)
        for split, rules in result[arm].items():
            for kind, rows in rules.items():
                check_records(rows, prior[arm][split][kind])
        print("Verified state transfers", arm, flush=True)
    if (
        origin != q.m.base.fingerprint(engine.model)
        or cfg != config()
        or files != z.fitted()["files"]
    ):
        raise ValueError("Changed deployment")
    t.c.save(DONE, cfg, result, checked)


def job():
    from campaign import Work

    return Work(
        "partial-span",
        DONE,
        ("./torch-run", "dense_partial_span.py"),
        (z.READY, d.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
