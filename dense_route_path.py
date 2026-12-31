"""Native last-position trace with small and reversed interventions at layer 2."""

import math
import struct
import sys
from pathlib import Path

import dense_route_boundary as v
from binding_portable import checksum
from skills_probe import digest

p = v.p
SCRIPT = Path(__file__)
INC = SCRIPT.with_suffix(".inc")
ROOT = v.ROOT / "path"
CPP, EXE, BUILD = ROOT / "trace.cpp", ROOT / "trace", ROOT / "built.json"
WEAK, REVERSE = EXTRA = ("weak", "reverse")
NAMES = (*v.ARMS[:-1], *EXTRA, v.BACK)
POINTS = ("F2", *(f"{tag}{j}" for j in range(3, 26) for tag in ("A", "F")))
FINAL = (*POINTS, "norm", "scores")
STEP = struct.Struct(f"<{2 * len(NAMES)}d")
HEADER = len(NAMES) * (v.PRE.size + v.POST.size)
STRIDE = HEADER + len(POINTS) * STEP.size


def source():
    text = p.CPP.read_text()
    changes = (
        ("#include <vector>", "#include <vector>\n#include <string>"),
        (
            "Fit, Center, Shuffle, Reset",
            "Fit, Shuffled, Midpoint, Weak, Reverse, Reset",
        ),
        ("{0,1,0,0,0,2,3,4,0}", "{0,1,0,0,0,2,3,4,0,0,0}"),
        ("struct State {", INC.read_text() + "\nstruct State {\n    Trace trace;"),
        (
            "    const char *names[]=",
            """    if(s.seen==2 && s.trace.next<Trace::Steps)
        return s.trace.follow(t,ask,s.arm,s.dim,s.n);
    const char *names[]=""",
        ),
        (
            "if(s.arm==Reset) check",
            """s.trace.initial(s.arm,x,s.base,t,s.dim);
        if(s.arm==Reset) check""",
        ),
        (
            '&& s.seen==3,"Missing capture"',
            '&& s.seen==3 && s.trace.next==Trace::Steps,"Missing capture"',
        ),
        (
            'check(bool(raw),"Incomplete measurement");',
            """s.trace.write(raw,s.dim);
    check(bool(raw),"Incomplete measurement");""",
        ),
    )
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError("Unexpected native program layout")
        text = text.replace(old, new)
    return text


def recipe():
    return {
        "driver": checksum(SCRIPT),
        "parent": p.recipe(),
        "source": digest(source()),
        "arms": list(NAMES),
        "sites": list(FINAL),
    }


def built(file=BUILD):
    doc = p.c.load(file, recipe())
    if CPP.read_text() != source() or doc != {"executable": checksum(EXE)}:
        raise ValueError("Trace source or binary changed")
    return doc


def build():
    if BUILD.exists():
        return built()
    cfg = recipe()
    ROOT.mkdir(parents=True, exist_ok=True)
    CPP.write_text(source())
    p.c.trace.v.runner.BUILD.build(CPP, EXE)
    p.c.save(BUILD, cfg, {"executable": checksum(EXE)}, built)


def marker(w, group):
    return ROOT / v.marker(w, group).name


def config(w, group):
    return {
        "trace": recipe(),
        "built": built(),
        "width": w,
        "group": group,
        "archive": checksum(v.marker(w, group)),
    }


def validate(step):
    if any(not math.isfinite(x) or x < 0 for values in step.values() for x in values):
        raise ValueError("Invalid layer measurement")
    if (
        step[v.JOINT] != step[v.BACK]
        or step[v.SEARCH] != step[v.ALL]
        or step[v.JOINT][0]
        or step[v.REST][1]
        or not step[v.REST][0]
        or step[v.JOINT][1] != step[v.REST][0]
    ):
        raise ValueError("Layer endpoint mismatch")


def verify_amplitudes(raw):
    for arm, fraction in zip(EXTRA, (1 / 256, 1), strict=True):
        for pos in range(4):
            actual = raw[arm][pos]
            expected = raw[v.FIT][pos] * fraction
            if not math.isclose(actual, expected, rel_tol=0.01, abs_tol=1e-12):
                raise ValueError("Incorrect intervention amplitude")


def unpack(block, reference):
    if len(block) != STRIDE:
        raise ValueError("Incomplete layer record")
    parts = {}
    offset = v.PRE.size * len(NAMES)
    for j, k in enumerate(NAMES):
        raw = [
            *v.PRE.unpack_from(block, j * v.PRE.size),
            *v.POST.unpack_from(block, offset + j * v.POST.size),
        ]
        if k in v.ARMS and raw != reference[k]:
            raise ValueError("Original run changed with extra observations")
        if any(not math.isfinite(x) or x < 0 for x in raw) or raw[-1] >= 131072:
            raise ValueError("Invalid native result")
        parts[k] = raw
    verify_amplitudes(parts)
    path = []
    for j in range(len(POINTS)):
        row = STEP.unpack_from(block, HEADER + j * STEP.size)
        path.append({k: row[2 * i : 2 * i + 2] for i, k in enumerate(NAMES)})
    for i in (8, 9):
        path.append({k: (x[i], x[i + 2]) for k, x in parts.items()})
    for step in path:
        validate(step)
    if any(path[0][k] != (x[1], x[5]) for k, x in parts.items()):
        raise ValueError("Layer 2 position changed")
    return path, {k: x[-1] for k, x in parts.items()}


def decode(path, prior):
    repeats = v.repeats(len(prior))
    if path.stat().st_size != (len(prior) + len(repeats)) * STRIDE:
        raise ValueError("Truncated path measurements")
    with path.open("rb") as f:
        rows = []
        copies = {}
        for i, ref in enumerate(prior):
            raw = f.read(STRIDE)
            rows.append(unpack(raw, ref))
            if i in repeats:
                copies[i] = raw
        if any(f.read(STRIDE) != copies[i] for i in repeats):
            raise ValueError("Layer trace did not repeat")
    return rows


def checked(w, group, file=None):
    dest = marker(w, group)
    doc = p.c.load(file or dest, config(w, group))
    meta, prior, _ = v.checked(w, group)
    trace = dest.with_suffix(".bin")
    if not 0 < doc["seconds"] < 86400 or checksum(trace) != doc["sha256"]:
        raise ValueError("Changed path measurements")
    return meta, decode(trace, prior), doc["seconds"]


def run(w, group):
    dest = marker(w, group)
    if dest.exists():
        return checked(w, group)
    cfg = config(w, group)
    _, prior, _ = v.checked(w, group)
    entries, _ = v.inputs(group)
    files, extra = v.paths(w)

    def measure(ids, sink):
        data = [entries[i] for i in ids]
        tmp, elapsed = p.runner.execute(
            w,
            files,
            data + [data[i] for i in v.repeats(len(data))],
            EXE,
            sink,
            head=f"{v.DIMS[w]} ",
            extra=extra,
        )
        return tmp, decode(tmp, [prior[i] for i in ids]), elapsed

    indices = v.repeats(len(entries))
    trial, expected, _ = measure(indices, dest.with_suffix(".pilot.json"))
    trial.unlink()
    print("Verified trace pilot", w, group, len(expected), flush=True)
    tmp, observed, seconds = measure(range(len(entries)), dest)
    if expected != [observed[j] for j in indices]:
        raise ValueError("Trace pilot changed")
    v.paths(w)
    final = dest.with_suffix(".bin")
    tmp.replace(final)
    p.c.save(
        dest,
        cfg,
        {"seconds": seconds, "sha256": checksum(final)},
        lambda f: checked(w, group, f),
    )
    print("Verified movement", w, group, len(observed), round(seconds, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "route-path-build",
        BUILD,
        ("flock", ".local/action-fit.lock", "python3", "-B", SCRIPT.name, "build"),
        (p.BUILD,),
    )
    for group in (v.OTHER, v.ARCHIVE):
        for w in (v.a.NARROW, v.a.WIDE):
            yield Work(
                "route-path-" + w + "-" + group,
                marker(w, group),
                (*v.u.c.d.job().command[:-2], SCRIPT.name, w, group),
                (BUILD, p.BUILD, p.FILES, v.u.DONE, v.marker(w, group)),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build() if sys.argv[1] == "build" else run(*sys.argv[1:])
