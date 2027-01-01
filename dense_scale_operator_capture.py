"""Validate operator-targeted writes on actual repeated activations from two panels."""

import math
import sys
from pathlib import Path

import dense_scale_operator_fit as fit
import dense_scale_work_swap as w
from binding_portable import checksum
from skills_probe import digest
from width_study import read

src, j, c = fit.src, fit.j, fit.c
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "held"
READY = ROOT / "results.json"
FILES = (fit.COPY, fit.LESS, "reload")
DUP = tuple(range(0, 384, 24))


def marker(m):
    if m not in FILES:
        raise ValueError("Unknown activation test")
    return ROOT / (m + ".json")


def deployment(m):
    return fit.deployment(fit.COPY if m == "reload" else m)


def config(m):
    return {
        "driver": checksum(SCRIPT),
        "name": m,
        "native": src.built(),
        "model": deployment(m)[1],
        "panel": digest(w.joined()),
        "fit": read(fit.READY)["digest"],
    }


def offsets():
    ids = w.joined()[1]
    return src.offsets(
        [len(x) for x in ids] + [len(ids[i]) for i in DUP], src.h.width(src.SOURCE)
    )


def verify(m, raw):
    points = offsets()
    count = w.N * len(w.PANELS)
    with raw.open("rb") as h:
        for k, i in enumerate(DUP, count):
            h.seek(points[k])
            record = h.read(points[k + 1] - points[k])
            h.seek(points[i])
            if h.read(points[i + 1] - points[i]) != record:
                raise ValueError("Duplicate prompt diverged")
    if m != fit.LESS:
        return
    with raw.open("rb") as a, marker(fit.COPY).with_suffix(".bin").open("rb") as b:
        for k in range(count):
            n = points[k + 1] - points[k] - src.TAIL
            if a.read(n) != b.read(n):
                raise ValueError("Unexpected input difference")
            a.seek(src.TAIL, 1)
            b.seek(src.TAIL, 1)


def captured(m, file=None, verify_data=False):
    doc = j.c.load(file or marker(m), config(m))
    raw = marker(m).with_suffix(".bin")
    if raw.stat().st_size != offsets()[-1] or not 0 < doc["seconds"] < 900:
        raise ValueError("Incomplete activation replay")
    if m == "reload" and doc["sha"] != captured(fit.COPY)["sha"]:
        raise ValueError("Parent restoration failed")
    if verify_data:
        if checksum(raw) != doc["sha"]:
            raise ValueError("Changed replay")
        verify(m, raw)
    return doc


def run(m):
    path = marker(m)
    if path.exists():
        return captured(m, verify_data=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(m)
    width, ref, paths = deployment(m)
    fit.d.tr.r.t.a.verify(ref, paths)
    ids = w.joined()[1]
    raw, sec = c.base.native.execute(
        width, paths, ids + [ids[i] for i in DUP], src.EXE, path
    )
    fit.d.tr.r.t.a.verify(ref, paths)
    verify(m, raw)
    sha = checksum(raw)
    raw.replace(path.with_suffix(".bin"))
    j.c.save(
        path, cfg, {"sha": sha, "seconds": sec}, lambda file: captured(m, file, True)
    )
    print("Verified layer 22 inputs", m, len(ids), round(sec, 2), flush=True)


def score_config():
    return {
        "measurement": checksum(SCRIPT),
        "fit": read(fit.READY)["digest"],
        "records": [read(marker(m))["digest"] for m in FILES],
    }


def checked(file=READY):
    doc = j.c.load(file, score_config())
    if set(doc) != set(w.PANELS):
        raise ValueError("Missing question family")
    for rec in doc.values():
        fit.validate(rec["energy"])
        if not 0 <= rec["residual"] < math.inf or not 0 < rec["size"] < math.inf:
            raise ValueError("Bad effect measurement")
    return doc


def predicted(points, start, inputs, weights, right):
    import numpy as np

    def outputs(m):
        with marker(m).with_suffix(".bin").open("rb") as h:
            rows = []
            for k in range(start, start + len(inputs)):
                h.seek(points[k + 1] - src.TAIL)
                rows.append(np.fromfile(h, dtype="<f4", count=fit.f.W))
        return np.vstack(rows).astype(float)

    actual = outputs(fit.LESS) - outputs(fit.COPY)
    expected = (inputs @ (weights[fit.LESS] - weights[fit.COPY])) @ right
    return actual, expected


def score():
    import numpy as np

    import bit_tensors

    if READY.is_file():
        return checked()
    cfg = score_config()
    info = fit.checked(verify=True)
    for m in FILES:
        captured(m, verify_data=True)
    weights, right = fit.read_weights(bit_tensors.library())
    path = marker(fit.COPY).with_suffix(".bin")
    points = offsets()
    doc = {}
    for i, name in enumerate(w.PANELS):
        start = i * w.N
        qs, ids, _ = w.panel(name)
        inputs, phrases = fit.extract(qs, ids, w.KINDS, path, points[start:])
        if phrases != info["phrases"]:
            raise ValueError("Changed token pair")
        energy = fit.metrics(inputs, weights, right)
        width = len(weights[fit.COPY])
        with path.open("rb") as h:
            final = []
            for k in range(start, start + len(qs)):
                h.seek(points[k + 1] - src.TAIL - 4 * width)
                final.append(np.fromfile(h, dtype="<f4", count=width))
        actual, expected = predicted(
            points, start, np.stack(final).astype(float), weights, right
        )
        size = float(np.sum(actual**2))
        error = float(np.sum((actual - expected) ** 2)) / size
        doc[name] = {"energy": energy, "residual": error, "size": size}
        print(
            name,
            "normalized residual",
            error,
            "target",
            energy[fit.LESS][fit.LESS],
            "other",
            energy[fit.MORE][fit.LESS],
            flush=True,
        )
    j.c.save(READY, cfg, doc, checked)


def jobs():
    from campaign import Work

    yield fit.job()
    deps = [fit.READY, src.BUILD, *next(w.jobs()).requires]
    for m in FILES:
        yield Work(
            "operator-capture-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(marker(m))
    yield Work(
        "operator-score",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--operator-score"),
        tuple(deps),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "score":
            score()
        else:
            run(sys.argv[1])
