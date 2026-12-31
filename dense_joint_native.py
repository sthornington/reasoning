"""Test whether the two weight changes reproduce first-only and later-only activation swaps."""

import math
import struct
import sys
from pathlib import Path

import dense_count_cross_trial as native
import dense_joint_patch as tap
from binding_portable import checksum
from width_study import read

e, p, c = tap.e, tap.trace, tap.c
SCRIPT = Path(__file__)
N = 256
SAMPLE = tuple(range(0, N, 32))


def marker(w):
    tap.width(w)
    return tap.ROOT / (w + ".json")


def config(w):
    return {
        "source": checksum(SCRIPT),
        "build": tap.built(),
        "archive": read(p.marker(w))["digest"],
        "edits": read(e.DONE)["digest"],
        "formula": e.config(),
        "width": w,
        "inputs": c.d.PIN,
        "conditions": list(tap.ORDER),
    }


def parse(block, dim):
    stride = 4 * dim + p.REC.size
    if len(block) != len(tap.ORDER) * stride:
        raise ValueError("Missing conditions")
    parts = {m: block[i * stride : (i + 1) * stride] for i, m in enumerate(tap.ORDER)}
    if (
        parts[tap.ALL] != parts[e.EARLY]
        or parts[e.HOLD] != parts[tap.SELF]
        or parts[e.HOLD] != parts[tap.BACK]
    ):
        raise ValueError("Failed full exchange, self replacement or rollback")
    scores = {}
    states = {}
    for m, v in parts.items():
        z = list(p.REC.unpack(v[-p.REC.size :]))
        if (
            not all(math.isfinite(q) for q in z)
            or z[8] not in range(131072)
            or z[8] in p.x.TARGETS[4:6]
            or max(z[:4] + z[6:8]) > z[9]
        ):
            raise ValueError("Vocabulary failure")
        scores[m] = z
        states[m] = struct.unpack("<" + str(dim) + "f", v[: -p.REC.size])

    def dist(a, b):
        total = sum((x - y) ** 2 for x, y in zip(states[a], states[b], strict=True))
        if not math.isfinite(total):
            raise ValueError("Nonfinite movement")
        return total

    movement = {m: dist(m, e.HOLD) for m in tap.ORDER}
    error = [
        [dist(goal, m) for m in (e.START, e.BODY)] for goal in (tap.FIRST, tap.LATER)
    ]
    return {"scores": scores, "movement": movement, "error": error}


def decode(file, w, n=N):
    dim = tap.width(w)
    stride = (4 * dim + p.REC.size) * len(tap.ORDER)
    inputs = n + (len(SAMPLE) if n == N else 0)
    if file.stat().st_size != stride * inputs:
        raise ValueError("Wrong payload length")
    with file.open("rb") as f:
        rows = [parse(f.read(stride), dim) for _ in range(n)]
        if n == N:
            for i in SAMPLE:
                f.seek((n + SAMPLE.index(i)) * stride)
                check = f.read(stride)
                f.seek(i * stride)
                if check != f.read(stride):
                    raise ValueError("Different duplicate")
    return rows


def compare(rows):
    if len(rows) != N:
        raise ValueError("Incomplete histories")
    vals = {m: [p.winner(z["scores"][m]) for z in rows] for m in tap.ORDER}
    gold = p.g.tab.labels()[1]
    ref = vals[e.RESTORE]
    results = {}
    for m, v in vals.items():
        movement = sum(z["movement"][m] for z in rows)
        same = sum(u != k for u, k in zip(v, vals[e.HOLD], strict=True))
        results[m] = [movement, same, *p.g.tab.stats(ref, v, gold)]
    errors = []
    for i, m in enumerate((tap.FIRST, tap.LATER)):
        size = results[m][0]
        if not size > 0:
            raise ValueError("No activation response")
        errors.append([sum(z["error"][i][k] for z in rows) / size for k in range(2)])
    return {"outcomes": results, "relative": errors}


def checked(w, file=None, verify=False):
    dest = marker(w)
    data = c.load(file or dest, config(w))
    raw = dest.with_suffix(".bin")
    rows = data["rows"]
    if (
        data["summary"] != compare(rows)
        or len(data["hash"]) != 64
        or not 0 < data["seconds"] < 86400
    ):
        raise ValueError("Inconsistent rows")
    if [z["scores"][e.RESTORE] for z in rows] != p.checked(w)["rows"][-N:]:
        raise ValueError("Independent unmodified file did not match")
    if verify and (checksum(raw) != data["hash"] or rows != decode(raw, w)):
        raise ValueError("Changed experiment")
    return data


def run(w):
    dest = marker(w)
    if dest.exists():
        return checked(w, verify=True)
    cfg = config(w)
    e.checked(verify=True)
    paths = e.files(w, tap.FILES[0])
    extra = tuple(e.files(w, m)[1] for m in tap.FILES[1:])
    original = c.d.inputs()[512:]
    if len(original) != N:
        raise ValueError("Wrong cohort")
    smoke = dest.with_name(w + "-sample.json")
    tmp, _ = native.execute(w, paths, original[::64], tap.exe(w), smoke, extra=extra)
    expected = decode(tmp, w, n=4)
    if [v["scores"][e.RESTORE] for v in expected] != p.checked(w)["rows"][-N::64]:
        raise ValueError("Unchanged smoke test mismatch")
    tmp.unlink()
    print("Verified first activation swaps and independent baseline", w, flush=True)
    tmp, seconds = native.execute(
        w,
        paths,
        original + [original[i] for i in SAMPLE],
        tap.exe(w),
        dest,
        extra=extra,
    )
    rows = decode(tmp, w)
    if expected != rows[::64]:
        raise ValueError("Changed control")
    data = {
        "rows": rows,
        "hash": checksum(tmp),
        "seconds": seconds,
        "summary": compare(rows),
    }
    e.checked(verify=True)
    tmp.replace(dest.with_suffix(".bin"))
    c.save(dest, cfg, data, lambda f: checked(w, f, verify=True))
    print("Verified causal checks", w, data["summary"]["relative"], flush=True)


def jobs():
    from campaign import Work

    yield e.job()
    yield tap.job()
    for w in e.WIDTHS:
        yield Work(
            "sort-patch-" + w,
            marker(w),
            (*c.d.job().command[:-2], SCRIPT.name, w),
            (e.DONE, tap.BUILT, p.marker(w)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
