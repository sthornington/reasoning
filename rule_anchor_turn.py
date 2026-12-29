"""Compare assigned versus rotated work under the same activation constraint."""

import math
from collections import Counter

import rule_rank_sort as rank
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

anchor, m, fit = rank.anchor, rank.m, rank.fit
lessons, work = fit.lessons, fit.lessons.work
ROOT = anchor.ROOT / "turn"
DONE = ROOT / "trained.json"
STEP = 0.2
PARENT = "during"
EDITS = ("away", "toward")
ARMS = ("rotated", *EDITS)


def path(key):
    if key not in ARMS:
        raise ValueError("Unknown work assignment")
    return ROOT / (key + ".gguf")


def job():
    from campaign import Work

    return Work(
        "rule-anchor-turn",
        DONE,
        ("./torch-run", "rule_anchor_turn.py"),
        (anchor.DONE, fit.opening.DONE),
    )


def config():
    return {
        "version": 1,
        "base": anchor.config(),
        "during": anchor.checked()[PARENT]["sha256"],
        "rotations": work.TOKENS[work.ROTATED],
        "angle_tangent": STEP,
    }


def matched(before, after):
    if len(before) != lessons.STEPS:
        raise ValueError("Missing training step")
    changes = 0
    for (tools, valid), (other, rotated) in zip(before, after, strict=True):
        if tools != other or len(tools) != 12 or len(valid) != 4:
            raise ValueError("Changed action or puzzle count")
        for (x, y), (p, t) in zip(valid, rotated, strict=True):
            if (
                x != p
                or y == t
                or work.split(y) != work.split(t)
                or Counter(y) != Counter(t)
            ):
                raise ValueError("Unmatched work rotation")
            changes += 1
    return changes


def schedule(tok, original):
    _, _, _, epochs, order = lessons.material()
    items = work.encoded(tok, epochs, work.ROTATED)
    if digest(items) != work.TOKENS[work.ROTATED]:
        raise ValueError("Work tokens differ")
    result = []
    for i, (tools, _) in enumerate(original):
        puzzles = []
        for indices in order:
            ep, j = indices[i]
            puzzles.extend([list(pair) for pair in items[ep][j]])
        result.append([tools, puzzles])
    return result, matched(original, result)


def products(original, rotated, step=STEP):
    """Rotate full products in a normalized two-dimensional plane without materializing them."""
    import torch

    def cpu(pair):
        return tuple(t.detach().cpu().double() for t in pair)

    u, v = cpu(original), cpu(rotated)
    aa, bb, ab = rank.inner(u, u), rank.inner(v, v), rank.inner(u, v)
    if not (aa > 0 and bb > 0 and 0 < step < 1):
        raise ValueError("Invalid update")
    cosine = ab / math.sqrt(aa * bb)
    residual = bb - ab * ab / aa
    if not residual > 1e-8 * bb:
        raise ValueError("No independent direction")
    scale = math.sqrt(aa / residual)
    c = 1 / math.hypot(1, step)
    edits = {}
    geometry = [cosine]
    for label, sign in zip(EDITS, (-1, 1), strict=True):
        h = sign * c * step * scale
        a = c - h * ab / aa
        pair = (
            torch.cat([original[0], rotated[0]]),
            torch.cat([original[1].float() * a, rotated[1].float() * h], dim=1).half(),
        )
        edits[label] = pair
        actual = cpu(pair)
        norm = math.sqrt(rank.inner(actual, actual) / aa)
        dot = rank.inner(actual, u) / aa
        side = (rank.inner(actual, v) - dot * ab) * scale / aa
        geometry.extend([norm, math.sqrt(max(0, 1 + norm * norm - 2 * dot)), side])
    check_geometry(geometry, step)
    return edits, geometry


def check_geometry(g, step=STEP):
    cosine, n1, d1, s1, n2, d2, s2 = g
    c = 1 / math.hypot(1, step)
    if not (
        -1 < cosine < 1
        and all(math.isfinite(x) for x in g)
        and max(
            abs(n1 - 1),
            abs(n2 - 1),
            abs(d1 - d2),
            abs(d1 - math.sqrt(2 - 2 * c)),
            abs(d2 - math.sqrt(2 - 2 * c)),
            abs(s1 + step * c),
            abs(s2 - step * c),
        )
        < 0.001
    ):
        raise ValueError("Unbalanced directions")


def validate(data, ref):
    files = data["files"]
    if (
        data["changes"] != 4 * lessons.STEPS
        or len(data["geometry"]) != len(anchor.SITES)
        or set(files) != set(ARMS)
        or len({ref["sha256"], *(f["sha256"] for f in files.values())}) != 4
        or len(data["training"]) != lessons.STEPS
        or any(
            len(step) != 2 or any(not 0 <= v < math.inf for v in step)
            for step in data["training"]
        )
        or files["rotated"]["bytes"] != ref["bytes"]
        or files["away"]["bytes"] != files["toward"]["bytes"]
        or not 4 * fit.PARAMETERS < files["away"]["bytes"] < 4 * fit.PARAMETERS + 65536
    ):
        raise ValueError("Incomplete comparison")
    for item in data["geometry"]:
        check_geometry(item)
    for rec in files.values():
        for (n, f, a, b), (count, _, base, _) in zip(
            rec["predictions"], ref["predictions"], strict=True
        ):
            if n != count or a != base or not (0 <= f <= n and 0 <= b < math.inf):
                raise ValueError("Changed native diagnosis")


def checked(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed work trial")
    validate(data, anchor.checked()[PARENT])
    for key, rec in data["files"].items():
        if (
            path(key).stat().st_size != rec["bytes"]
            or checksum(path(key)) != rec["sha256"]
        ):
            raise ValueError("Changed adapter")
    return data["files"]


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    original, groups = anchor.material(True)
    src, _ = m.layer_trial.file_info(anchor.MODEL)
    gg = m.base.tensors.library()
    engine, _ = m.load_deployed(gg, m.base.decode(gg, src, cfg["base"]["model"]))
    before = m.base.fingerprint(engine.model)
    control, n = schedule(engine.tok, original)
    batches = [m.nt.transfer.batch(g, engine.tok.pad_token_id, "cuda") for g in groups]
    baseline = anchor.observe(engine, batches)
    space, _ = anchor.collect(engine, batches[0], groups[0])
    parent = rank.original(gg, "cuda", PARENT)
    with fit.attach(engine, anchor.SITES, parent):
        if (
            anchor.comparison(baseline, anchor.observe(engine, batches))
            != anchor.checked()[PARENT]["predictions"]
        ):
            raise ValueError("Parent failed replay")
    rotated, loss = fit.train(
        engine, anchor.SITES, control, constrain=anchor.constrain(space)
    )
    weights = {"rotated": rotated, **{k: [] for k in EDITS}}
    geometry = []
    for u, v in zip(parent, rotated, strict=True):
        edits, site = products(u, v)
        for name in EDITS:
            weights[name].append(edits[name])
        geometry.append(site)
    files = {}
    for name, params in weights.items():
        with fit.attach(engine, anchor.SITES, params):
            active = anchor.observe(engine, batches)
        loaded = fit.down_lora.export(
            gg, path(name), params, layers=anchor.SITES, alpha=2 * len(params[0][0])
        )
        with fit.attach(engine, anchor.SITES, loaded):
            if anchor.observe(engine, batches) != active or active == baseline:
                raise ValueError("Reload changed behavior")
        if baseline != anchor.observe(engine, batches):
            raise ValueError("Failed rollback")
        files[name] = {
            "sha256": checksum(path(name)),
            "bytes": path(name).stat().st_size,
            "predictions": anchor.comparison(baseline, active),
        }
        print("Reloaded", name, files[name]["bytes"], flush=True)
    data = {"changes": n, "training": loss, "geometry": geometry, "files": files}
    if (
        m.base.fingerprint(engine.model) != before
        or checksum(src) != cfg["base"]["model"]
        or cfg != config()
    ):
        raise ValueError("Changed parent")
    validate(data, anchor.checked()[PARENT])
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified matched work edits", flush=True)


if __name__ == "__main__":
    run()
