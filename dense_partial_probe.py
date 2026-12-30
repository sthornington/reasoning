"""Causal transfer on withheld conjunctions, separate from native generation."""

import math
from pathlib import Path

import dense_partial_fit as z
from binding_portable import checksum
from width_study import read

t, q = z.t, z.q
DONE = z.ROOT / "causal.json"
RAW, LEARNED, NOISE = POLICIES = ("intact", "projected", "random")
CATEGORIES = ("change", "stable", "equivalent")
SPLITS = ("endings", "structures")


def config():
    return {
        "source": checksum(Path(__file__)),
        "params": read(z.READY)["digest"],
        "start": t.lock()["digest"],
        "fit": z.config(True),
        "seed": z.SEED + 997,
    }


def category(i, goal):
    if i // 3 != goal // 3 or i == goal or not (0 <= i < 6 and 0 <= goal < 6):
        raise ValueError("Not a transfer")
    if {i % 3, goal % 3} == {0, 2}:
        return "equivalent"
    return "change" if i < 3 else "stable"


def trials(forward):
    import torch.nn.functional as F

    scores, (owner, _, labels), _, _ = forward
    if set(owner.tolist()) != set(range(12)):
        raise ValueError("Missing target")
    loss = F.cross_entropy(scores, labels, reduction="none")
    success = scores.argmax(-1) == labels
    return [
        [float(loss[owner == j].sum()), bool(success[owner == j].all())]
        for j in range(6, 12)
    ]


def displaced(engine, rows, axes, direction, seed):
    import torch

    goals, donors = z.design(direction, z.SWAP)
    mask = [True] * 6
    batch = q.pack(engine, z.pairs(rows, goals, mask)[0])
    raw = q.forward(engine, batch)
    generator = torch.Generator(device=axes.device).manual_seed(seed)
    noise = torch.randn((6, axes.size(0)), device=axes.device, generator=generator)
    actual = z.forward(engine, rows, axes, goals, donors, mask)
    sham = z.forward(engine, rows, axes, goals, donors, mask, noise)
    if not torch.allclose(
        actual[-1].norm(dim=-1), sham[-1].norm(dim=-1), atol=1e-5, rtol=1e-5
    ) or not torch.equal(raw, q.forward(engine, batch)):
        raise ValueError("Length or rollback mismatch")
    for result in (actual, sham):
        if not torch.equal(raw[batch[1][0] < 6], result[0][batch[1][0] < 6]):
            raise ValueError("Changed untouched donor")
    measures = [trials(out) for out in ((raw, batch[1], None, None), actual, sham)]
    for j, g in enumerate(goals):
        yield category(j, g), [series[j] for series in measures]


def assess(engine, params, axes, held):
    import torch

    z.validate_basis(axes)
    if len(held) != 96:
        raise ValueError("Expected new endings and new structures")
    out = {split: {m: [] for m in CATEGORIES} for split in SPLITS}
    with torch.no_grad(), q.fit.attach(engine, z.r.anchor.SITES, params):
        for start in range(0, len(held), 6):
            rows = held[start : start + 6]
            for direction in (1, -1):
                for kind, scores in displaced(
                    engine, rows, axes, direction, z.SEED + 997 + start + direction
                ):
                    out[SPLITS[start // 48]][kind].append(scores)
    return out


def counts(records):
    base = [item[0][1] for item in records]
    out = []
    for i in range(3):
        solved = [item[i][1] for item in records]
        out.append(
            (
                sum(solved),
                sum(y and not x for x, y in zip(base, solved, strict=True)),
                sum(x and not y for x, y in zip(base, solved, strict=True)),
                sum(item[i][0] for item in records) / len(records),
            )
        )
    return out


def verdict(data):
    base, swap, noise = counts(data["change"])
    return (
        swap[0] > base[0]
        and swap[0] > noise[0]
        and all(counts(data[kind])[1][2] == 0 for kind in ("equivalent", "stable"))
    )


def checked(file=DONE):
    data = t.c.load(file, config())
    if set(data) != {z.START, *read(z.READY)["data"]["files"]}:
        raise ValueError("Incomplete experiment")
    for layouts in data.values():
        if set(layouts) != set(SPLITS):
            raise ValueError("Missing split")
        for conditions in layouts.values():
            if set(conditions) != set(CATEGORIES):
                raise ValueError("Missing conditions")
            for cases in conditions.values():
                if len(cases) != 32 or any(
                    len(entry) != 3
                    or any(
                        type(hit) != bool or not 0 <= loss < math.inf
                        for loss, hit in entry
                    )
                    for entry in cases
                ):
                    raise ValueError("Invalid cases")
    return data


def run():
    import torch

    if DONE.exists():
        return checked()
    cfg = config()
    files = z.fitted()["files"]
    held = t.study()[1][t.N : 192]
    gg, engine, prior = z.load()
    original = q.m.base.fingerprint(engine.model)
    out = {}
    for arm in (z.START, *files):
        basis = z.basis(z.SWAP if arm == z.START else arm)
        axes = torch.load(basis, map_location="cuda", weights_only=True)
        params = (
            prior
            if arm == z.START
            else z.r.factors(gg, z.adapter(arm), {"widths": [t.b.t.a.sizes(t.K)] * 26})
        )
        out[arm] = assess(engine, params, axes, held)
        print(
            "Checked intervention",
            arm,
            {k: verdict(v) for k, v in out[arm].items()},
            flush=True,
        )
    if (
        q.m.base.fingerprint(engine.model) != original
        or config() != cfg
        or z.fitted()["files"] != files
    ):
        raise ValueError("Different deployment after intervention")
    t.c.save(DONE, cfg, out, checked)


def job():
    from campaign import Work

    return Work(
        "partial-causal", DONE, ("./torch-run", "dense_partial_probe.py"), (z.READY,)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
