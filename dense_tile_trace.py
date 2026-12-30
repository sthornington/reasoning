"""Independently propagate the same 256 prompts through the standalone files."""

import math
import sys
from array import array
from pathlib import Path

import dense_tile_trial as t
from binding_portable import checksum
from width_study import read

b, c, v = t.b, t.b.c, t.v
WIDE = "wide"
ORDER = (WIDE, t.BASE, *t.ORDER)
SITES = (2, 9, 17, 25, "normalized")
ROOT = b.ROOT / "trajectory"


def marker(arm):
    if arm not in ORDER:
        raise ValueError("Unregistered file")
    return ROOT / (arm + ".json")


def model(arm):
    marker(arm)
    if arm == WIDE:
        return c.BASE
    return b.path(t.BASE if arm == t.RESET else arm)


def config(arm):
    marker(arm)
    sha = (
        c.t.info(c.PARENT)["model"]
        if arm == WIDE
        else b.files()["models"][t.BASE if arm == t.RESET else arm]
    )
    return {
        "code": checksum(Path(__file__)),
        "role": arm,
        "model": sha,
        "native": c.d.capture_config(),
        "projection": read(t.check.DONE)["digest"],
        "exports": read(b.DONE)["digest"],
        "wide": None if arm == WIDE else read(marker(WIDE))["digest"],
        "runtime": c.t.search.c.m.runtime.checked(),
    }


def vectors(file, site):
    if site not in SITES:
        raise ValueError("Unregistered site")
    index = 52 if site == "normalized" else 2 * site + 1
    with file.open("rb") as stream:
        rows = []
        for j in range(256):
            stream.seek(j * c.trace.STRIDE + index * 3072 * 4)
            z = array("f")
            z.fromfile(stream, 3072)
            if not all(map(math.isfinite, z)):
                raise ValueError("Nonfinite states")
            rows.append(z)
    return rows


def checked(arm, file=None):
    target = marker(arm)
    doc = c.load(file or target, config(arm))
    raw = target.with_suffix(".bin")
    if (
        raw.stat().st_size != 256 * c.trace.STRIDE
        or checksum(raw) != doc["states"]
        or len(doc["errors"]) != len(SITES)
        or any(
            len(e) != 2 or not all(0 <= a < math.inf for a in e) for e in doc["errors"]
        )
    ):
        raise ValueError("Invalid propagated states")
    if arm == WIDE and any(any(x) for x in doc["errors"]):
        raise ValueError("Nonzero reference error")
    if arm == t.RESET and doc != checked(t.BASE):
        raise ValueError("Restored Local has different traces")
    return doc


def run(arm):
    dest = marker(arm)
    if dest.exists():
        return checked(arm)
    ROOT.mkdir(exist_ok=True, parents=True)
    t.check.checked()
    if arm != WIDE:
        checked(WIDE)
    cfg = config(arm)
    raw = dest.with_suffix(".bin")
    c.d.capture_file(model(arm), cfg["model"], c.d.inputs(), raw, held=True)
    parent = marker(WIDE).with_suffix(".bin")
    errors = [v.error(vectors(parent, s), vectors(raw, s)) for s in SITES]
    if errors[-2] != v.error(v.vectors(parent, 0), v.vectors(raw, 0)) or cfg != config(
        arm
    ):
        raise ValueError("Incorrect site or changed model")
    c.save(
        dest,
        cfg,
        {"states": checksum(raw), "errors": errors},
        lambda f: checked(arm, f),
    )
    print("Verified propagated residuals", arm, errors, flush=True)


def jobs():
    from campaign import Work

    for j, arm in enumerate(ORDER):
        deps = [t.check.DONE, c.d.TRACED]
        if j:
            deps.append(marker(ORDER[j - 1]))
        yield Work(
            "tiles-trace-" + arm,
            marker(arm),
            (*c.d.job().command[:-2], "dense_tile_trace.py", arm),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
