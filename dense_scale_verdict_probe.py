"""Measure the causal effect of each answer direction before a proposed symbol."""

import math
import sys
from pathlib import Path

import dense_scale_verdict_axes as axes
from binding_portable import checksum
from skills_probe import digest
from width_study import read

n, v, w, d, j = axes.n, axes.v, axes.w, axes.d, axes.j
SCRIPT = Path(__file__)
ROOT = v.ROOT / "probe"
TRAIN = v.TRAIN
TEST = "test"
VEC = axes.VEC
REC = v.c.trace.REC
STRIDE = d.h.stage().stride(d.SOURCE)
ORDER = (0, 1, -1, 0)


def marker(part):
    if part not in (TRAIN, TEST):
        raise ValueError("Unknown sample")
    return ROOT / (part + ".json")


def config(part):
    return {
        "driver": checksum(SCRIPT),
        "dataset": checksum(v.SCRIPT),
        "input": digest(v.sample(part)),
        "native": n.checked(),
        "directions": read(axes.READY)["digest"],
        "model": d.deployment(w.ZERO)[1],
    }


def shifts():
    return [
        [VEC.pack(*(s * axes.STEP * t for t in x)) for s in ORDER]
        for x in axes.checked()
    ]


def validate(part, path):
    signal = shifts()
    if path.stat().st_size != 4 * len(v.sample(part)) * STRIDE:
        raise ValueError("Missing interventions")
    with path.open("rb") as f:
        for _, _, axis, _ in v.sample(part):
            rows = [f.read(STRIDE) for _ in ORDER]
            if rows[0] != rows[-1]:
                raise ValueError("Failed within-prompt restoration")
            split = STRIDE - REC.size - VEC.size
            before = VEC.unpack_from(rows[0], split)
            for k, row in enumerate(rows):
                if row[:split] != rows[0][:split]:
                    raise ValueError("Changed input to the edit")
                if not all(
                    math.isfinite(x) for x in REC.unpack_from(row, STRIDE - REC.size)
                ):
                    raise ValueError("Invalid token scores")
                if ORDER[k]:
                    expected = VEC.pack(
                        *(
                            x + y
                            for x, y in zip(
                                before, VEC.unpack(signal[axis][k]), strict=True
                            )
                        )
                    )
                    if expected != row[split : split + VEC.size]:
                        raise ValueError("Different activation change")


def checked(part, file=None, verify=False):
    doc = j.c.load(file or marker(part), config(part))
    raw = marker(part).with_suffix(".bin")
    if (
        not 0 < doc["seconds"] < 3600
        or doc["count"] != len(v.sample(part))
        or raw.stat().st_size != 4 * doc["count"] * STRIDE
    ):
        raise ValueError("Incomplete probe")
    if verify:
        if checksum(raw) != doc["sha"]:
            raise ValueError("Changed probe")
        validate(part, raw)
    return doc


def run(part):
    path = marker(part)
    if path.exists():
        return checked(part, verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(part)
    width, ref, paths = d.deployment(w.ZERO)
    d.tr.r.t.a.verify(ref, paths)
    signal = shifts()
    seq = []
    shift = path.with_suffix(".delta")
    with shift.open("wb") as stream:
        for _, ids, axis, _ in v.sample(part):
            for change in signal[axis]:
                seq.append(ids)
                stream.write(change)
    raw, sec = v.c.base.native.execute(width, paths, seq, n.EXE, path, extra=(shift,))
    d.tr.r.t.a.verify(ref, paths)
    validate(part, raw)
    doc = {"sha": checksum(raw), "count": len(v.sample(part)), "seconds": sec}
    raw.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, doc, lambda f: checked(part, f, True))
    print(
        "Verified directional responses", part, doc["count"], round(sec, 2), flush=True
    )


def jobs():
    from campaign import Work

    for part in (TRAIN, TEST):
        yield Work(
            "verdict-probe-" + part,
            marker(part),
            (*j.c.d.job().command[:-2], SCRIPT.name, part),
            (n.BUILD, axes.READY, v.READY, w.marker(w.READ, v.c.RESET)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
