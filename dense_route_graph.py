"""Audit private dispatch counts on a fixed repeated subset without CUDA graph capture."""

import os
import sys
from pathlib import Path

import dense_route_runtime as u
from binding_portable import checksum
from dense_channel_report import table
from followups import row

v, t, p = u.v, u.t, u.p
SCRIPT = Path(__file__)
ROOT = u.ROOT / "uncached"
ENV = "GGML_CUDA_DISABLE_GRAPHS"


def marker(w):
    return ROOT / u.marker(w).name


def config(w):
    return {
        "driver": checksum(SCRIPT),
        "runtime": u.config(w),
        "full": checksum(u.marker(w)),
        "environment": ENV,
    }


def indices(n):
    return v.repeats(n)


def summary(path, count):
    expected = (count + len(v.repeats(count))) * len(t.NAMES)
    low, high = u.observed(path)
    return {
        "expected": expected,
        "min": low,
        "max": high,
        "covered": low == high == expected,
    }


def compare(path, reference, selection):
    # Compare every byte, including all nine historical and two new arms.
    with path.open("rb") as a, reference.open("rb") as b:
        differences = 0
        for i in (*selection, *(selection[j] for j in v.repeats(len(selection)))):
            b.seek(i * t.STRIDE)
            old, new = b.read(t.STRIDE), a.read(t.STRIDE)
            if min(len(old), len(new)) != t.STRIDE:
                raise ValueError("Incomplete audit")
            differences += old != new
        if a.read(1):
            raise ValueError("Extra probes")
    return differences


def checked(w, file=None):
    dest = marker(w)
    doc = p.c.load(file or dest, config(w))
    path = dest.with_suffix(".bin")
    baseline = u.marker(w).with_suffix(".bin")
    prior = p.c.load(u.marker(w), u.config(w))
    sel = indices(len(v.inputs(u.s.GROUP)[0]))
    if (
        checksum(path) != doc["sha256"]
        or checksum(baseline) != prior["sha256"]
        or doc["counts"] != summary(dest.with_suffix(".log"), len(sel))
        or doc["changed"] != compare(path, baseline, sel)
        or not 0 < doc["seconds"] < 3600
    ):
        raise ValueError("Changed dispatch replay")
    return doc


def run(w):
    dest = marker(w)
    if dest.exists():
        return checked(w)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(w)
    entries, _ = v.inputs(u.s.GROUP)
    selection = indices(len(entries))
    batch = [entries[i] for i in selection]
    files, extra = v.paths(w)
    # Run in a separate process with the same variant and no CUDA graphs.
    old = {k: os.environ.get(k) for k in (ENV, "LD_LIBRARY_PATH")}
    os.environ[ENV] = "1"
    prev = old["LD_LIBRARY_PATH"]
    os.environ["LD_LIBRARY_PATH"] = str(u.cuda.ROOT.resolve()) + (
        os.pathsep + prev if prev else ""
    )
    try:
        tmp, sec = p.runner.execute(
            w,
            files,
            batch + [batch[i] for i in v.repeats(len(batch))],
            t.EXE,
            dest,
            head=f"{v.DIMS[w]} ",
            extra=extra,
        )
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    counts = summary(dest.with_suffix(".log"), len(batch))
    changed = compare(tmp, u.marker(w).with_suffix(".bin"), selection)
    v.paths(w)
    out = dest.with_suffix(".bin")
    tmp.replace(out)
    p.c.save(
        dest,
        cfg,
        {"sha256": checksum(out), "counts": counts, "changed": changed, "seconds": sec},
        lambda f: checked(w, f),
    )
    print("Graph check", w, counts, changed, flush=True)


def job(w):
    from campaign import Work

    return Work(
        "route-uncached-" + w,
        marker(w),
        (*v.u.c.d.job().command[:-2], SCRIPT.name, w),
        (u.marker(w), u.cuda.DONE, t.BUILD),
    )


def report():
    rows = []
    for w in (v.a.NARROW, v.a.WIDE):
        if not marker(w).is_file():
            continue
        data = checked(w)
        c = data["counts"]
        rows.append(
            row(
                w,
                c["expected"],
                c["min"],
                c["max"],
                "yes" if c["covered"] else "no",
                data["changed"],
                f"{data['seconds']:.2f}",
            )
        )
    if not rows:
        return []
    return [
        "Follow-up after observing uneven dispatch counts. We disabled CUDA graphs for ten fixed histories plus one repeat at eleven conditions. Expected counts multiplications per selected matrix over the 11 recorded histories. Changed counts full binary measurement records differing from the cached run. The subset leaves coverage on the other histories unverified.",
        "",
        *table("Width/Expected/Min/Max/Complete/Changed/Seconds", rows, 1),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
