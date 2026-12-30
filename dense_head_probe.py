"""Compare real packed head counts on fixed histories and fresh answer decisions."""

import math
import sys
from pathlib import Path
from time import monotonic

import dense_head_pack as out
import dense_value_score as d
from binding_portable import checksum
from skills_probe import digest
from width_study import read

s, h = out.s, out.h
p, earlier = d.p, d.d
ROOT = h.ROOT / "native"
DONE = ROOT / "measured.json"
SCORE = ROOT / "summary.json"
RESET = "reset"
RUNS = (s.WIDE, *h.ARMS, RESET)
VIEWS = ("histories", "answers")


def deployment(k):
    base, adapter = out.source()
    return (base if k in (s.WIDE, RESET) else out.file(k)), adapter


def inputs():
    return dict(zip(VIEWS, (s.cases()[1], p.panel()), strict=True))


def config():
    return {
        "script": checksum(Path(__file__)),
        "native": s.built(),
        "runner": s.runtime(),
        "deployment": read(out.DONE)["digest"],
        "panels": digest(inputs()),
        "reference": [read(m(s.WIDE))["digest"] for m in (earlier.marker, p.marker)],
    }


def path(k, view):
    if k not in RUNS or view not in VIEWS:
        raise ValueError("Unknown condition")
    return ROOT / (k + "-" + view + ".f32")


def checked(file=DONE, deep=False):
    data = s.c.load(file, config())
    if set(data) != set(RUNS):
        raise ValueError("Missing deployment")
    for k in RUNS:
        if set(data[k]) != set(VIEWS):
            raise ValueError("Missing evaluation")
        for view in VIEWS:
            entry = data[k][view]
            target = path(k, view)
            if target.stat().st_size != math.prod(earlier.COUNTS) * 4 or (
                deep and checksum(target) != entry["logits"]
            ):
                raise ValueError("Missing or changed predictions")
            if (
                not 0 < entry["seconds"] < math.inf
                or entry["bytes"] != sum(f.stat().st_size for f in deployment(k))
                or set(entry["buffers"]) != {"compute", "model", "KV", "adapter"}
            ):
                raise ValueError("Missing deployment costs")
    for view, module in zip(VIEWS, (earlier, p), strict=True):
        original = module.checked(s.WIDE)[s.RAW]
        for k in (s.WIDE, RESET):
            if (
                data[k][view]["logits"] != original["logits"]
                or data[k][view]["buffers"] != original["buffers"]
            ):
                raise ValueError("Original predictions changed")
        compact = [data[k][view] for k in h.ARMS]
        if any(
            t["bytes"] + out.REDUCTION != data[s.WIDE][view]["bytes"]
            or t["buffers"] != compact[0]["buffers"]
            for t in compact
        ):
            raise ValueError("Different runtime costs")
    return data


def measure():
    if DONE.exists():
        return checked(deep=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    out.checked()
    s.verify(s.WIDE)
    sets = inputs()
    data = {}
    for k in RUNS:
        files = deployment(k)
        data[k] = {}
        for view, ids in sets.items():
            dest = path(k, view)
            begin = monotonic()
            buffers = s.call(
                files, ("measure", "-", dest), ids, dest.with_suffix(".log")
            )
            data[k][view] = {
                "seconds": monotonic() - begin,
                "buffers": buffers,
                "logits": checksum(dest),
                "bytes": sum(f.stat().st_size for f in files),
            }
            print("Measured", k, view, len(ids), "histories", flush=True)
    out.checked()
    s.verify(s.WIDE)
    if config() != cfg:
        raise ValueError("Changed inputs")
    s.c.save(DONE, cfg, data, lambda file: checked(file, deep=True))


def score_config():
    return {
        "driver": config(),
        "logits": read(DONE)["digest"],
        "methods": [checksum(Path(m.__file__)) for m in (earlier, d)],
    }


def summaries(file=SCORE):
    data = s.c.load(file, score_config())
    if set(data) != set(h.ARMS):
        raise ValueError("Incomplete comparisons")
    for rows in data.values():
        if set(rows) != {*earlier.STAGES, *d.PARTS}:
            raise ValueError("Missing stage")
        for name, size in zip(
            (*earlier.STAGES, *d.PARTS), (*([64] * 4), *d.SIZES), strict=True
        ):
            err, delta, flips = rows[name]
            if not (
                0 <= err <= 1
                and 0 <= delta < math.inf
                and type(flips) is int
                and 0 <= flips <= size
            ):
                raise ValueError("Invalid summary")
    return data


def score():
    import numpy as np

    if SCORE.exists():
        return summaries()
    cfg = score_config()
    checked(deep=True)
    records = {}

    def arr(k, j):
        return np.memmap(path(k, VIEWS[j]), dtype="<f4", mode="r", shape=earlier.COUNTS)

    for k in h.ARMS:
        stages = earlier.summarize(arr(s.WIDE, 0), arr(k, 0))
        panel = d.responses(arr(s.WIDE, 1), arr(k, 1))
        records[k] = {**dict(zip(earlier.STAGES, stages, strict=True)), **panel}
        print("Compared", k, [r[2] for r in records[k].values()], flush=True)
    if score_config() != cfg:
        raise ValueError("Changed records")
    s.c.save(SCORE, cfg, records, summaries)


def jobs():
    from campaign import Work

    yield Work(
        "head-probe",
        DONE,
        (*s.c.d.job().command[:-2], "dense_head_probe.py", "measure"),
        (out.DONE, earlier.marker(s.WIDE), p.marker(s.WIDE)),
    )
    yield Work(
        "head-score", SCORE, ("./torch-run", "dense_head_probe.py", "score"), (DONE,)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"measure": measure, "score": score}[sys.argv[1]]()
