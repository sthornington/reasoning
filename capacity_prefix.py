"""Compare full-reply training and training to the first greedy error, in place."""

import math

import capacity_codes as base
from inquiry import write
from skills_probe import digest
from width_study import read

m, t, x = base.m, base.t, base.x
lessons = base.lessons
PREFIX, FULL, QUIET = m.PREFIX
STEPS = 4
DONE = m.ROOT / "prefix.json"


def config():
    prior = base.checked()
    if prior["count"] != 1 or m.f.HIDDEN % STEPS:
        raise ValueError("Changed update budget")
    return {
        **base.config(),
        "version_prefix": 1,
        "steps": STEPS,
        "sites": {
            k: prior["sites"][base.QUIET if k == QUIET else base.CHOSEN]
            for k in m.PREFIX
        },
        "study": digest(prior),
    }


def objective(prefix, record):
    """Use the original next-token targets up to and including the first error."""

    def score(losses, correct, lengths):
        import torch

        masks, counts = [], []
        for ok in correct.split(lengths):
            matched = ok.long().cumprod(0)
            counts.append(matched.sum())
            masks.append(torch.cat((matched.new_ones(1), matched[:-1])))
        record.extend(torch.stack(counts).tolist())
        costs = losses.split(lengths)
        if not prefix:
            return torch.stack([v.mean() for v in costs]).sum()
        return torch.stack(
            [
                (v * mask).sum() / mask.sum()
                for v, mask in zip(costs, masks, strict=True)
            ]
        ).sum()

    return score


def update(entry, prev, step):
    """Fill another disjoint slice of rows in the original packed matrix."""
    import torch

    raw, levels, scale, ids, shifts = entry
    if (
        not 0 <= step < STEPS
        or len(ids) % STEPS
        or ids.shape != shifts.shape
        or ids.shape[1] != 1
    ):
        raise ValueError("Wrong update shape")
    if step == 0:
        if prev is not None:
            raise ValueError("Duplicate first update")
        prev = (raw, levels, scale, torch.zeros_like(ids), torch.zeros_like(shifts))
    index, change = prev[-2:]
    rows = slice(step, None, STEPS)
    if change[rows].any() or not torch.all(shifts[rows].abs() == 1):
        raise ValueError("Invalid change or repeated row")
    index[rows] = ids[rows]
    change[rows] = shifts[rows]
    if (change != 0).sum() != (step + 1) * len(ids) // STEPS:
        raise ValueError("Skipped an update")
    return prev


def intermediate(entry):
    _, levels, scale, ids, shifts = entry
    return (levels.scatter_add(1, ids, shifts) * scale).bfloat16()


def train(engine, gg, book, key, sites, encoded, *, source=base.BASE, auxiliary=None):
    import torch

    body = t.core.backbone_of(engine)
    entries, weights, trace = {}, {}, []
    for step in range(STEPS):
        reached = []
        with base.apply(body, weights):
            grads = base.gradients(
                engine,
                encoded,
                sites,
                objective(key in (PREFIX, QUIET), reached),
                auxiliary=auxiliary,
            )
        if len(reached) != len(encoded):
            raise ValueError("Incomplete calibration")
        trace.append(reached)
        # Base weights are restored before checking the original quantizer.
        next_edits = base.prepare(gg, book, body, grads, count=1)
        for i in sites:
            entries[i] = update(next_edits[i], entries.get(i), step)
            weights[i] = intermediate(entries[i])
        del grads, next_edits
        print(key, step + 1, sum(reached), "correct prefix tokens", flush=True)
    exported = base.export(gg, book, key, sites, entries, 1, source=source)
    if any(not torch.equal(weights[i], exported[i]) for i in sites):
        raise ValueError("Step accumulation changed on export")
    return exported, trace


def execute(engine, gg, cfg):
    import transfer

    examples = lessons.examples()
    training = [transfer.encode(engine.tok, r) for r in examples[0]]
    panels = [lessons.payload(engine.tok, rows, "cuda") for rows in examples]
    return run_updates(
        engine, gg, cfg, base.BASE, training, panels, {key: None for key in m.PREFIX}
    )


def run_updates(engine, gg, cfg, source, training, panels, objectives, observe=None):
    """Use the same training, packed readback and restoration for each intervention."""
    import torch

    body = t.core.backbone_of(engine)
    if source in cfg["sites"] or set(objectives) != set(cfg["sites"]):
        raise ValueError("Unexpected update arms")

    def scores(key):
        if observe is not None:
            observe(key)
        return [
            lessons.measure(
                engine.model.lm_head, x.forward(body, batch), labels, lengths
            )
            for batch, labels, lengths in panels
        ]

    original = x.forward(body, panels[0][0])
    book = gg.GGUFReader(str(m.path(source)))
    files, trace, losses = {}, {}, {}
    with t.rollback(engine):
        baseline = m.decode(gg, source)
        t.core.restore(engine, baseline)
        clean = x.forward(body, panels[0][0])
        losses[source] = scores(source)
        for key, sites in cfg["sites"].items():
            weights, trace[key] = train(
                engine,
                gg,
                book,
                key,
                sites,
                training,
                source=source,
                auxiliary=objectives[key],
            )
            with base.apply(body, weights):
                expected = x.forward(body, panels[1][0])
            t.core.restore(engine, m.decode(gg, key))
            if not torch.equal(expected, x.forward(body, panels[1][0])):
                raise ValueError("Exported weights changed responses")
            losses[key] = scores(key)
            files[key] = {**cfg["base"], "sha256": m.checksum(m.path(key))}
            t.core.restore(engine, baseline)
            if not torch.equal(clean, x.forward(body, panels[0][0])):
                raise ValueError("Intervention rollback failed")
            print(key, "checked", flush=True)
    if not torch.equal(original, x.forward(body, panels[0][0])):
        raise ValueError("Parent rollback failed")
    return {
        "files": files,
        "trace": trace,
        "lengths": list(panels[0][2]),
        "losses": losses,
    }


def validate_updates(cfg, data, files, source, count):
    if (
        set(data["files"]) != set(files)
        or set(data["trace"]) != set(files)
        or set(data["losses"]) != {*files, source}
    ):
        raise ValueError("Missing prefix comparison")
    lengths = data["lengths"]
    if len(lengths) != count or any(
        type(n) is not int or not 2 <= n <= 24 for n in lengths
    ):
        raise ValueError("Invalid reply lengths")
    first = None
    hashes = {cfg["base"]["sha256"]}
    for k in files:
        trace = data["trace"][k]
        if len(trace) != STEPS or any(
            len(row) != len(lengths)
            or any(
                type(v) is not int or not 0 <= v <= n
                for v, n in zip(row, lengths, strict=True)
            )
            for row in trace
        ):
            raise ValueError("Invalid token accounting")
        if first is not None and first != trace[0]:
            raise ValueError("Initial prefixes disagree")
        first = trace[0]
        meta = data["files"][k]
        if (
            meta != {**cfg["base"], "sha256": meta["sha256"]}
            or m.path(k).stat().st_size != meta["bytes"]
            or len(meta["sha256"]) != 64
            or meta["sha256"] in hashes
        ):
            raise ValueError("Changed size or duplicate file")
        hashes.add(meta["sha256"])
    for pair in data["losses"].values():
        if len(pair) != 2 or any(
            set(group) != {"first", "all"}
            or any(
                len(costs) != count or any(not 0 <= value < math.inf for value in costs)
                for costs in group.values()
            )
            for group in pair
        ):
            raise ValueError("Missing or invalid loss")


def validate(cfg, data):
    validate_updates(cfg, data, m.PREFIX, base.BASE, lessons.COUNT)
    if data["losses"][base.BASE] != base.checked()["losses"][base.BASE]:
        raise ValueError("Baseline replay changed")


def checked():
    doc = read(DONE)
    cfg = config()
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed prefix intervention")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "prefix-weights", DONE, ("./torch-run", "capacity_prefix.py"), (base.DONE,)
    )


def run():
    import torch

    import card_focus

    cfg = config()
    torch.set_num_threads(2)
    if m.checksum(m.path(base.BASE)) != cfg["base"]["sha256"]:
        raise ValueError("Wrong uniform base")
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        data = execute(engine, gg, cfg)
    if cfg != config() or any(
        m.checksum(m.path(k)) != v["sha256"]
        for k, v in {base.BASE: cfg["base"], **data["files"]}.items()
    ):
        raise ValueError("Unexpected change to deployment")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
