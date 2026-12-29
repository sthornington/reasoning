"""Cross the positions used to choose channels with the source of layer inputs."""

import channel_feedback as c
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

j, m, t = c.j, c.m, c.t
FIXED, STREAM = m.SOURCE_INPUTS
DONE = j.ROOT / "channel-source.json"


def config():
    wide = j.checked()
    local = c.checked()
    refs = {FIXED: local["files"][c.LOCAL], STREAM: wide["files"][j.JOINT]}
    cfg = {
        **c.config(wide),
        "source_test": 1,
        "matches": {k: v["sha256"] for k, v in refs.items()},
        "position_counts": {FIXED: 200, STREAM: 136 * j.d.r.pg.SAMPLES},
    }
    return (
        cfg,
        wide["files"][j.BASE]["indices"],
        {k: v["indices"][0] for k, v in refs.items()},
    )


def samples(batch):
    ids, points = batch
    if len(ids) != 136 or len(points[0]) != 200 or len(points[1]) != 200:
        raise ValueError("Expected the original calibration batch")
    return {FIXED: batch, STREAM: (ids, j.d.r.pg.sample_points(points[1][-len(ids) :]))}


def equal_states(a, b):
    import torch

    if len(a) != m.COUNT or not all(
        torch.equal(x, y) for x, y in zip(a, b, strict=True)
    ):
        raise ValueError("State replay failed")


def experiment(engine, gg, cfg, initial, first):
    batches = samples(t.calibration(engine.tok, "cuda"))
    indices, checks, states, original = {}, {}, {}, {}
    for k, batch in batches.items():
        n = cfg["position_counts"][k]
        if len(batch[1][0]) != n:
            raise ValueError("Position count changed")
        original[k] = t.capture(engine, batch)[0]
        indices[k], checks[k], states[k] = c.fit(
            engine,
            gg,
            batch,
            original[k],
            initial,
            c.LOCAL,
            {**cfg, "decisions": n},
            propagate=k == STREAM,
            full=k == STREAM,
        )
        if indices[k][0].tolist() != first[k]:
            raise ValueError("First selection differs from corresponding control")
        equal_states(original[k], t.capture(engine, batch)[0])
    result = j.pack_selected(
        engine, gg, cfg, {k: m.path(k) for k in batches}, indices, checks
    )
    for k, batch in batches.items():
        with t.rollback(engine):
            t.core.restore(engine, m.decode(gg, k))
            equal_states(states[k], t.capture(engine, batch)[0])
        equal_states(original[k], t.capture(engine, batch)[0])
    return result


def validate(cfg, data, initial, first):
    if set(first) != set(m.SOURCE_INPUTS) or set(cfg["matches"]) != set(first):
        raise ValueError("Missing source control")
    c.validate(cfg, data, initial, first_layers=first)
    if any(v["sha256"] in cfg["matches"].values() for v in data["files"].values()):
        raise ValueError("Control replayed without any new intervention")


def checked():
    cfg, initial, first = config()
    doc = read(DONE)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed activation source study")
    validate(cfg, doc["data"], initial, first)
    return doc["data"]


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg, initial, first = config()
    source = j.b.o.path(j.b.SOURCE)
    if m.checksum(source) != cfg["parent"]:
        raise ValueError("Wrong intact checkpoint")
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg, cfg, initial, first)
    if (
        config()[0] != cfg
        or m.checksum(source) != cfg["parent"]
        or any(m.checksum(m.path(k)) != v["sha256"] for k, v in data["files"].items())
    ):
        raise ValueError("Changed physical file")
    validate(cfg, data, initial, first)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def job():
    from campaign import Work

    return Work(
        "channel-source", DONE, ("./torch-run", "channel_source.py"), (j.DONE, c.DONE)
    )


def report():
    if not DONE.exists():
        return []
    data = checked()
    joint, local = j.checked(), c.checked()
    rows = []
    for ref, seq, n in [
        (FIXED, c.LOCAL, 200),
        (j.JOINT, STREAM, 136 * j.d.r.pg.SAMPLES),
    ]:
        records = {**joint["files"], **local["files"], **data["files"]}
        for k, mode in ((ref, "Intact"), (seq, "Earlier cuts")):
            info = records[k]
            diff = [
                len(set(a) - set(b))
                for a, b in zip(records[ref]["indices"], info["indices"], strict=True)
            ]
            if diff[0]:
                raise ValueError("First layer mismatch")
            rows.append(
                row(
                    m.ALL[k],
                    n,
                    mode,
                    f"{info['parameters']:,}",
                    f"{info['bytes']:,}",
                    sum(diff),
                    f"{j.x.error(data, info['losses']):.4f}",
                )
            )
    return [
        "### Should channel selection use inputs from the intact model?",
        "",
        "The [crossed comparison](ACTIVATIONS.md#do-later-cuts-need-intact-inputs-or-more-positions) changes which inputs reach later layers while choosing weights. Decision positions include tool actions. Distributed positions span the same 136 sequences. They also increase the position count. All files minimize local deletion error without a residual target. Changed counts channel replacements relative to selecting with intact inputs at the same positions. Error measures the reloaded response to 32 separate premise changes. The [free answers](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) test whether a closer response preserves decisions.",
        "",
        "| File | Positions | Layer inputs | Parameters | Bytes | Changed | Error |",
        "|---|---:|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    run()
