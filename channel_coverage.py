"""Vary calibration location with an equal number of observations per sequence."""

import random

import channel_source as s
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

j, m, c, t = s.j, s.m, s.c, s.t
FIXED, STREAM = m.COVERAGE
SEED = 833091
OVERLAP = 12  # Reproduced with the locked calibration tokenizer on CPU.
DONE = j.ROOT / "coverage.json"


def assignment(seed=SEED):
    """Use the same landmark for both sides of each training pair."""
    rng = random.Random(seed)
    out = []
    for count, low, n in [(32, 0, 8), (32, 8, 8), (36, 0, 16)]:
        offsets = list(range(low, low + n))
        rng.shuffle(offsets)
        choices = [offsets[i % n] for i in range(count)]
        rng.shuffle(choices)
        out.extend(v for x in choices for v in (x, x))
    return out


def sample(points):
    import torch

    idx, pos = points
    expected = torch.cat([torch.arange(n, device=idx.device) for n in (64, 136)])
    if (
        not torch.equal(idx, expected)
        or idx.shape != pos.shape
        or not (pos[:64] < pos[64:128]).all()
        or (pos < 0).any()
    ):
        raise ValueError("Wrong sequence layout")
    _, locations = j.d.r.pg.sample_points(pos[64:])
    grid = locations.reshape(136, 16)
    sampled = grid[idx, idx.new_tensor(assignment())]
    if not (sampled[:64] < sampled[64:128]).all() or (sampled > pos[64:][idx]).any():
        raise ValueError("Invalid distributed sample")
    overlap = len(
        set(zip(idx.tolist(), pos.tolist())) & set(zip(idx.tolist(), sampled.tolist()))
    )
    return (idx, sampled), overlap


def config():
    prior = j.checked()
    controls = s.checked()
    return {
        **c.config(prior),
        "coverage": 1,
        "seed": SEED,
        "overlap": OVERLAP,
        "landmarks": assignment(),
        "sources": {k: v["sha256"] for k, v in controls["files"].items()},
    }, prior


def experiment(engine, gg, cfg, prior):
    ids, points = t.calibration(engine.tok, "cuda")
    positions, overlap = sample(points)
    if overlap != OVERLAP:
        raise ValueError("Changed sample positions")
    batch = ids, positions
    original = t.capture(engine, batch)[0]
    initial = prior["files"][j.BASE]["indices"]
    indices, checks, states = {}, {}, {}
    for k in m.COVERAGE:
        indices[k], checks[k], states[k] = c.fit(
            engine,
            gg,
            batch,
            original,
            initial,
            c.LOCAL,
            cfg,
            propagate=k == STREAM,
            full=False,
        )
        s.equal_states(original, t.capture(engine, batch)[0])
    if indices[FIXED][0].tolist() != indices[STREAM][0].tolist():
        raise ValueError("Mismatched initial channel selection")
    data = j.pack_selected(
        engine, gg, cfg, {k: m.path(k) for k in m.COVERAGE}, indices, checks
    )
    for k in m.COVERAGE:
        with t.rollback(engine):
            t.core.restore(engine, m.decode(gg, k))
            s.equal_states(states[k], t.capture(engine, batch)[0])
        s.equal_states(original, t.capture(engine, batch)[0])
    return {**data, "overlap": overlap}


def validate(cfg, data, prior):
    if (
        set(data["files"]) != set(m.COVERAGE)
        or data["energy"] != prior["energy"]
        or type(data["overlap"]) is not int
        or data["overlap"] != OVERLAP
    ):
        raise ValueError("Missing paired source comparison")
    first = data["files"][FIXED]["indices"][0]
    c.validate(
        cfg,
        data,
        prior["files"][j.BASE]["indices"],
        first_layers={k: first for k in m.COVERAGE},
    )
    if any(v["sha256"] in cfg["sources"].values() for v in data["files"].values()):
        raise ValueError("Control duplicated")


def checked():
    cfg, prior = config()
    doc = read(DONE)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed coverage experiment")
    validate(cfg, doc["data"], prior)
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "channel-coverage",
        DONE,
        ("./torch-run", "channel_coverage.py"),
        (j.DONE, c.DONE, s.DONE),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg, prior = config()
    src = j.b.o.path(j.b.SOURCE)
    if m.checksum(src) != cfg["parent"]:
        raise ValueError("Different intact file")
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg, cfg, prior)
    if (
        config()[0] != cfg
        or m.checksum(src) != cfg["parent"]
        or any(m.checksum(m.path(k)) != v["sha256"] for k, v in data["files"].items())
    ):
        raise ValueError("Source or export changed")
    validate(cfg, data, prior)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def report():
    if not DONE.exists():
        return []
    data = checked()
    controls = {**s.checked()["files"], **c.checked()["files"]}
    rows = []
    for k, ref in ((FIXED, s.FIXED), (STREAM, c.LOCAL)):
        info = data["files"][k]
        old = controls[ref]
        changed = sum(
            len(set(x) - set(y))
            for x, y in zip(old["indices"], info["indices"], strict=True)
        )
        rows.append(
            row(
                m.ALL[k],
                m.ALL[ref],
                changed,
                f"{info['parameters']:,}",
                f"{info['bytes']:,}",
                *(f"{j.x.error(data, v['losses']):.4f}" for v in (old, info)),
            )
        )
    return [
        "### Did the same number of observations help when spread through the prompt?",
        "",
        f"The [location test](ACTIVATIONS.md#does-it-matter-where-we-sample-the-same-200-positions) retains the earlier calibration set and uses the same number of observations per sequence for the exchange step. Both samples shared {data['overlap']} of 200 positions. Changed counts replacement channels across all layers at the same input source. Errors use 32 separate premise pairs. [Real answers](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) are scored independently.",
        "",
        "| File | Reference | Changed | Parameters | Bytes | Decision error | Distributed error |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    run()
