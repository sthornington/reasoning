"""Verify exported edits with fixed work and then with independent generation."""

import math
import sys
from pathlib import Path

import dense_scale_verdict_fit as fit
from binding_portable import checksum
from width_study import read

j, w, v, p = fit.j, fit.w, fit.v, fit.p
SCRIPT = Path(__file__)
ROOT = v.ROOT / "evaluation"
ORDER = (*fit.EDITS, fit.RELOAD)
DUP = tuple(range(0, w.N * len(w.PANELS), 32))


def marker(m):
    if m not in ORDER:
        raise ValueError("Unexpected edit")
    return ROOT / (m + ".json")


def config(m):
    return {
        "driver": checksum(SCRIPT),
        "pre": read(p.marker(p.TEST))["digest"],
        "model": fit.deployment(m)[1],
        "manifest": read(fit.READY)["digest"],
        "probe": p.n.checked(),
    }


def measure(path, m):
    values = []
    n = len(v.sample(p.TEST))
    if path.stat().st_size != p.STRIDE * (n + len(DUP)):
        raise ValueError("Missing rows")
    with path.open("rb") as f, p.marker(p.TEST).with_suffix(".bin").open("rb") as old:
        for i, (_, _, index, _) in enumerate(v.sample(p.TEST)):
            raw = f.read(p.STRIDE)
            old.seek(4 * i * p.STRIDE)
            initial = old.read(p.STRIDE)
            end = p.STRIDE - p.REC.size - p.VEC.size
            if initial[:end] != raw[:end]:
                raise ValueError("Changed down inputs")
            if m == fit.RELOAD and initial != raw:
                raise ValueError("Restoration failed")
            scores = p.REC.unpack_from(raw, p.STRIDE - p.REC.size)
            if not all(math.isfinite(x) for x in scores):
                raise ValueError("Bad score")
            values.append(scores[2 * index] - scores[2 * index + 1])
        for k, i in enumerate(DUP, n):
            f.seek(p.STRIDE * k)
            extra = f.read(p.STRIDE)
            f.seek(p.STRIDE * i)
            if extra != f.read(p.STRIDE):
                raise ValueError("Changed duplicate")
    return values


def checked(m, file=None):
    doc = j.c.load(file or marker(m), config(m))
    raw = marker(m).with_suffix(".bin")
    if (
        not 0 < doc["seconds"] < 900
        or checksum(raw) != doc["sha"]
        or measure(raw, m) != doc["margins"]
    ):
        raise ValueError("Unverified result")
    return doc


def run(m):
    path = marker(m)
    if path.exists():
        return checked(m)
    ROOT.mkdir(parents=True, exist_ok=True)
    p.checked(p.TEST, verify=True)
    cfg = config(m)
    width, ref, paths = fit.deployment(m)
    fit.d.tr.r.t.a.verify(ref, paths)
    seq = [t[1] for t in v.sample(p.TEST)]
    seq += [seq[i] for i in DUP]
    shift = path.with_suffix(".delta")
    shift.write_bytes(bytes(len(seq) * p.VEC.size))
    raw, sec = v.c.base.native.execute(width, paths, seq, p.n.EXE, path, extra=(shift,))
    fit.d.tr.r.t.a.verify(ref, paths)
    doc = {"sha": checksum(raw), "margins": measure(raw, m), "seconds": sec}
    raw.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, doc, lambda file: checked(m, file))
    print("Verified exported verdict measurement", m, len(doc["margins"]), flush=True)


writer = j.d.previous.isolate(w)
writer.ROOT = ROOT / "free"
writer.SCRIPT = SCRIPT
writer.STEPS = tuple((w.WRITE, m) for m in ORDER)
writer.deployment = fit.deployment
original = writer.config
validate = writer.checked


def free_config(task, m):
    return {
        **original(task, m),
        "base": checksum(w.SCRIPT),
        "files": read(fit.READY)["digest"],
    }


def free_check(task, m, file=None):
    doc = validate(task, m, file)
    if m == fit.RELOAD:
        base = w.checked(w.WRITE, w.ZERO)
        if any(doc[k] != base[k] for k in ("rows", "inputs", "work")):
            raise ValueError("Original answers did not return")
    return doc


writer.config, writer.checked = free_config, free_check


def jobs():
    from campaign import Work

    deps = [fit.READY, p.marker(p.TEST)]
    for task in ("scores", w.WRITE):
        for m in ORDER:
            path = marker(m) if task == "scores" else writer.marker(w.WRITE, m)
            yield Work(
                "verdict-" + task + "-" + m,
                path,
                (*j.c.d.job().command[:-2], SCRIPT.name, task, m),
                tuple(deps),
            )
            deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        task, m = sys.argv[1:]
        if task == "scores":
            run(m)
        elif task == w.WRITE:
            writer.run(task, m)
        else:
            raise ValueError("Unknown comparison")
