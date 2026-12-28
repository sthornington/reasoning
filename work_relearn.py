"""Fit the same repair independently at a new width, using only local activations."""

import math

import work_orientation as o
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

f, w = o.f, o.delta.w
PARENT = "order-cut-mapped"
FULL = "local-cut-full"
ROTATE = "local-cut-rotate"
SCALE = "local-cut-scale"
DONE = f.ROOT / "relearn" / "complete.json"


def config():
    info = f.info(PARENT)
    return {
        "version": 1,
        "base": f.config("cut")["base"],
        "parent": info["sha256"],
        "layers": info["layers"],
        "inputs": digest(w.examples()),
        "ridge": w.RIDGE,
        "bytes": info["bytes"],
        "seed": o.SEED,
        "scale": 1.0,
        "arms": list(f.LOCAL),
    }


def learn(source, tools, work):
    """No width, layer IDs, model names, or reference model tensors are required."""
    if set(tools) != set(work) or set(work) != set(range(len(source))):
        raise ValueError("Incomplete layer captures")
    quiet = []
    replay = []
    for i, (a, b) in enumerate(source):
        quiet.append((w.solve(a, tools[i], work[i], False), b))
        replay.append((w.solve(a, tools[i], work[i], True), b))
    return o.delta.change(source, quiet, replay, 1.0)[0]


def controls(source, repaired):
    import torch

    rng = torch.Generator().manual_seed(o.SEED)
    edits = {k: [] for k in (SCALE, ROTATE)}
    stats = {k: [] for k in f.LOCAL}
    for (a, b), (u, v) in zip(source, repaired, strict=True):
        if not torch.equal(b, v) or u.shape != a.shape:
            raise ValueError("Changed output or size")
        x, d, y = (
            a.cpu().double(),
            u.cpu().double() - a.cpu().double(),
            b.cpu().double(),
        )
        values = {
            FULL: u.cpu().double(),
            SCALE: o.attenuate(x, d, y),
            ROTATE: x + o.rotate_group(x, d, rng),
        }
        for k, z in values.items():
            rounded = z.to(dtype=a.dtype)
            stats[k].append(o.metrics(x, d, rounded.double(), y, k == ROTATE))
            if k in edits:
                edits[k].append((rounded.to(a.device), b))
    return {FULL: repaired, **edits}, stats


def run():
    import torch

    torch.set_num_threads(2)
    cfg = config()
    DONE.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), f.s.card_focus.deployed(f.MODELS["cut"]) as (engine, g):
        if checksum(f.model(PARENT)) != cfg["base"]:
            raise ValueError("Changed base")
        source = f.l.bridge.load_adapter(
            g, f.path(PARENT), cfg["parent"], f.l.cut.WIDTH
        )
        _, calcs, tools, probe = w.encode(engine.tok)
        if (len(calcs), len(tools)) != (256, 384):
            raise ValueError("Changed calibration")
        layers = list(range(len(source)))
        before = w.probe_logits(engine, probe)
        plain = f.p.capture(engine, calcs, layers)
        with f.s.d.install(engine, source):
            parent = w.probe_logits(engine, probe)
            actions = f.p.capture(engine, tools, layers)
        print("Captured", len(layers), len(tools), len(calcs), flush=True)
        updated = learn(source, actions, plain)
        edits, stats = controls(source, updated)
        data = {"stats": stats, "edits": {}}
        for k, pairs in edits.items():
            with f.s.d.install(engine, pairs):
                predicted = w.probe_logits(engine, probe)
            path = f.path(k)
            reloaded = f.s.d.export(g, path, pairs)
            if any(
                not torch.equal(x, y)
                for first, second in zip(pairs, reloaded, strict=True)
                for x, y in zip(first, second, strict=True)
            ):
                raise ValueError("Reload changed factors")
            with f.s.d.install(engine, reloaded):
                if not torch.equal(predicted, w.probe_logits(engine, probe)):
                    raise ValueError("Changed logits")
            if not torch.equal(before, w.probe_logits(engine, probe)):
                raise ValueError("Incomplete rollback")
            data["edits"][k] = {"sha256": checksum(path), "bytes": path.stat().st_size}
            print(k, o.summary(stats[k]), flush=True)
        with f.s.d.install(engine, source):
            if not torch.equal(parent, w.probe_logits(engine, probe)):
                raise ValueError("Parent did not replay")
    if cfg != config():
        raise ValueError("Stale sources")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def validate(cfg, data):
    if (
        set(data["stats"]) != set(f.LOCAL)
        or set(data["edits"]) != set(f.LOCAL)
        or len({cfg["parent"], *(v["sha256"] for v in data["edits"].values())}) != 4
    ):
        raise ValueError("Missing controls")
    for k, v in data["edits"].items():
        if (
            v["sha256"] != checksum(f.path(k))
            or v["bytes"] != cfg["bytes"]
            or v["bytes"] != f.path(k).stat().st_size
        ):
            raise ValueError("Changed file")
        stats = data["stats"][k]
        if len(stats) != o.l.cut.f.N or any(
            len(x) != 7 or not all(map(math.isfinite, x)) for x in stats
        ):
            raise ValueError("Invalid measurements")
        _, _, err, gram, cross, _ = o.summary(stats)
        if err >= 0.001 or (k == ROTATE and max(gram, cross) >= 0.002):
            raise ValueError("Control differs")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Stale fit")
    validate(doc["config"], doc["data"])
    return doc["data"]


def report():
    if not DONE.exists():
        return []
    v = checked()
    lines = [
        "### Can a second student learn its own repair?",
        "",
        "We [repeated the procedure at 2.69B](ACTIVATIONS.md#can-we-learn-the-repair-again-from-a-different-student) with its own order update, calculation and action activations. Both students share a base family, demonstrations and teacher. The local repair starts from the adapter fitted after narrowing. The transferred repair starts from the original wide model. The two parents differ. Each row uses one adapter at inference.",
        "",
        "| Narrow file | Total bytes | Step | Remaining | Max error | Cosine |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, values in v["stats"].items():
        step, norm, err, _, _, cos = o.summary(values)
        size = f.model(k).stat().st_size + v["edits"][k]["bytes"]
        lines.append(
            row(
                f.FILES[k],
                f"{size:,}",
                f"{step:.2%}",
                f"{norm:.2%}",
                f"{err:.4%}",
                f"{cos:.3f}",
            )
        )
    return [*lines, ""]


def closed_pairs(record):
    """Identify pairs where the student closed its own work on both variants."""
    rows = record["rows"]
    states = [state for _, batch in record["calls"] for _, state in batch][: len(rows)]
    closed = set()
    for i, (x, y) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        key = x["uid"].rsplit("-", 1)[0]
        if key != y["uid"].rsplit("-", 1)[0] or len(states) != len(rows):
            raise ValueError("Unpaired response")
        if states[2 * i : 2 * i + 2] == ["closed", "closed"]:
            closed.add(key)
    return closed


def shared_losses(stats):
    import layer_reserve as z

    parents = (o.PARENTS["cut"], PARENT)
    repairs = (o.TARGETS["cut"], FULL)
    if not all(k in stats for k in (*parents, *repairs, "teacher")):
        return []
    shared = set.intersection(*(stats[k][0] for k in parents))
    lost = shared - set.union(*(stats[k][0] for k in repairs))
    closed = set.intersection(*(closed_pairs(read(z.marker(k))) for k in repairs))
    lines = [
        "### Do the two narrow repairs lose the same problems?",
        "",
        "Both parents must solve the same pair before the two repairs. A shared loss requires both repairs to fail that pair. Closed counts shared losses where both repaired files closed their own work on both questions. This excludes premature end tokens and the deadline controller as necessary explanations for those losses.",
        "",
        "| Family | Both parents correct | Both lost | Teacher among losses | Closed |",
        "|---|---:|---:|---:|---:|",
    ]
    teacher, _, groups, *_ = stats["teacher"]
    for label, group in [*groups.items(), ("All", shared)]:
        ids = set(group) & shared
        misses = ids & lost
        lines.append(
            row(
                label,
                len(ids),
                len(misses),
                len(misses & teacher),
                len(misses & closed),
            )
        )
    return [*lines, ""]


def job():
    from campaign import Work

    return Work(
        "relearn-work", DONE, ("./torch-run", "work_relearn.py"), (f.marker("cut"),)
    )


if __name__ == "__main__":
    run()
