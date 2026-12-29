"""Separate protected restoration of the clue projection from the signed gate."""

import math

import rule_shield as shield
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r, f = shield.r, shield.f
ROOT = shield.ROOT / "clue"
DONE = ROOT / "fit.json"
METHODS = ("clue", "joint", "counter")
GATED = shield.path("protected")


def job():
    from campaign import Work

    return Work(
        "rule-clue-fit", DONE, ("./torch-run", "rule_clue_fit.py"), (shield.DONE,)
    )


def path(k):
    if k not in METHODS:
        raise ValueError("Unknown clue file")
    return ROOT / (k + ".gguf")


def config():
    frozen = shield.checked()
    cfg = read(shield.DONE)["config"]
    return {
        **cfg,
        "gated": frozen["files"]["protected"],
        "methods": list(METHODS),
        "shield": digest(frozen),
    }


def targets(cfg):
    import numpy as np

    out = []
    for panel in shield.trace.TRAIN:
        data = f.report.activations(panel)
        rows = [i * 2 + j for i in cfg["train"][panel][1] for j in (0, 1)]
        early, late = (
            np.stack(data[k][2]).astype(np.float64)[rows] for k in ("empty", "after")
        )
        out.append(early - late)
    combined = np.vstack(out)
    if combined.shape != (256, 24) or not np.isfinite(combined).all():
        raise ValueError("Different clue rows")
    return combined


def solve(q, unit, groups, y):

    gram = sum(x.T @ x / len(x) for x in groups)
    cross = y.T @ groups[0] / len(y)
    return shield.solve(q, unit, gram, cross, shield.LIMIT)


def export(gg, cfg):
    import numpy as np

    groups, _ = shield.positions(cfg)
    y = targets(cfg)

    def score(diff):
        return shield.metrics(groups, y, diff)

    def rows(file):
        source = gg.GGUFReader(str(file))
        return (
            r.b.p.values(source)[1]
            .data.reshape(r.b.WIDTH, 12 * 144)[cfg["rows"]]
            .copy()
        )

    if not np.array_equal(rows(f.PARENT), rows(GATED)):
        raise ValueError("Gate intervention changed clue rows")
    saved = {}

    def single(q, unit):
        saved["move"] = solve(q, unit, groups, y)
        return {"clue": saved["move"]}

    def joint(q, unit):
        return {"joint": saved["move"], "counter": -saved["move"]}

    one = f.write_updates(gg, cfg, single, path, score, projection=1)
    two = f.write_updates(gg, cfg, joint, path, score, projection=1, parent=GATED)
    if (
        not np.array_equal(rows(path("clue")), rows(path("joint")))
        or one["scores"]["project"] != two["scores"]["project"]
    ):
        raise ValueError("Unmatched clue interventions")
    return {k: {**one[k], **two[k]} for k in one}


def validate(cfg, data):
    files = data["files"]
    scores = data["scores"]
    changes = data["changes"]
    if (
        set(files) != set(METHODS)
        or len({cfg["parent"], cfg["gated"], *files.values()}) != 5
        or any(
            len(v) != 64 or path(k).stat().st_size != cfg["bytes"]
            for k, v in files.items()
        )
    ):
        raise ValueError("Unexpected deployments")
    if set(changes) != set(METHODS) or any(
        v != changes["clue"] for v in changes.values()
    ):
        raise ValueError("Changed magnitude")
    n, norm = changes["clue"]
    if (
        not 0 < n <= 24 * cfg["limit"]
        or not 0 < norm < math.inf
        or set(scores) != {"project", *METHODS}
        or scores["clue"] != scores["joint"]
        or scores["clue"][1:] != scores["counter"][1:]
        or any(scores["project"][1:])
        or any(
            len(v) != len(shield.SIZES) or not all(0 <= x < math.inf for x in v)
            for v in scores.values()
        )
        or sum(x * x for x in scores["joint"]) >= scores["project"][0] ** 2
    ):
        raise ValueError("Bad fitted clue rows")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Clue intervention changed")
    validate(doc["config"], doc["data"])
    return doc["data"]


def run():
    import bit_tensors

    cfg = config()
    parents = {f.PARENT: cfg["parent"], GATED: cfg["gated"]}
    if any(checksum(k) != v for k, v in parents.items()):
        raise ValueError("Changed input")
    ROOT.mkdir(parents=True, exist_ok=True)
    data = export(bit_tensors.library(), cfg)
    validate(cfg, data)
    if (
        cfg != config()
        or any(checksum(k) != v for k, v in parents.items())
        or any(checksum(path(k)) != v for k, v in data["files"].items())
    ):
        raise ValueError("Clue study changed")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified", data["scores"])


if __name__ == "__main__":
    run()
