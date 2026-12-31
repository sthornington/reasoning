"""Measure on-demand multiplication of the original GGUF at selected layers."""

import os
import re
import sys
from collections import Counter
from pathlib import Path

import dense_route_cuda as cuda
import dense_route_precision as s
from binding_portable import checksum

SCRIPT = Path(__file__)
t, v, p = s.t, s.v, s.p
ROOT = cuda.ROOT / "measure"


def marker(w):
    return ROOT / t.marker(w, s.GROUP).name


def config(w):
    return {
        "driver": checksum(SCRIPT),
        "checks": checksum(s.SCRIPT),
        "runtime": cuda.checked(),
        "original": t.config(w, s.GROUP),
        "record": checksum(t.marker(w, s.GROUP)),
        "width": w,
    }


def observed(path):
    counts = Counter()
    for value in re.findall(rb"ROUTE_FP32_MATRIX ([^\s]+)", path.read_bytes()):
        counts[value.decode()] += 1
    if set(counts) != cuda.e.SITES:
        raise ValueError("Did not verify all requested multiplications")
    return [min(counts.values()), max(counts.values())]


def checked(w, file=None):
    dest = marker(w)
    doc = p.c.load(file or dest, config(w))
    path = dest.with_suffix(".bin")
    if (
        not 0 < doc["seconds"] < 86400
        or checksum(path) != doc["sha256"]
        or observed(dest.with_suffix(".log")) != doc["dispatches"]
    ):
        raise ValueError("Changed computation or trace")
    meta, prior, baseline = s.references(w)
    return meta, baseline, s.decode(path, prior, baseline), doc["seconds"]


def run(w):
    dest = marker(w)
    if dest.exists():
        return checked(w)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(w)
    _, prior, original = s.references(w)
    files, extra = v.paths(w)
    entries, _ = v.inputs(s.GROUP)

    def measure(ids, sink):
        data = [entries[j] for j in ids]
        # Only the private recorder subprocess sees this CUDA variant.
        old = os.environ.get("LD_LIBRARY_PATH")
        os.environ["LD_LIBRARY_PATH"] = str(cuda.ROOT.resolve()) + (
            os.pathsep + old if old else ""
        )
        try:
            tmp, sec = p.runner.execute(
                w,
                files,
                data + [data[i] for i in v.repeats(len(data))],
                t.EXE,
                sink,
                head=f"{v.DIMS[w]} ",
                extra=extra,
            )
        finally:
            if old is None:
                os.environ.pop("LD_LIBRARY_PATH", None)
            else:
                os.environ["LD_LIBRARY_PATH"] = old
        dispatches = observed(sink.with_suffix(".log"))
        values = s.decode(tmp, [prior[i] for i in ids], [original[i] for i in ids])
        return tmp, values, sec, dispatches

    selection = v.repeats(len(entries))
    trial, expected, _, hits = measure(selection, dest.with_suffix(".pilot.json"))
    trial.unlink()
    print("Verified dispatch pilot", w, len(selection), hits, flush=True)
    raw, data, sec, hits = measure(range(len(entries)), dest)
    if [data[i] for i in selection] != expected:
        raise ValueError("Changed native pilot")
    v.paths(w)
    out = dest.with_suffix(".bin")
    raw.replace(out)
    p.c.save(
        dest,
        cfg,
        {"seconds": sec, "sha256": checksum(out), "dispatches": hits},
        lambda f: checked(w, f),
    )
    print("Verified alternate runtime", w, len(data), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "route-cuda-build",
        cuda.DONE,
        ("flock", ".local/action-fit.lock", "python3", "-B", cuda.SCRIPT.name),
        (t.BUILD,),
    )
    for w in (v.a.NARROW, v.a.WIDE):
        yield Work(
            "route-runtime-" + w,
            marker(w),
            (*v.u.c.d.job().command[:-2], SCRIPT.name, w),
            (cuda.DONE, t.BUILD, p.FILES, t.marker(w, s.GROUP), s.marker(w)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
