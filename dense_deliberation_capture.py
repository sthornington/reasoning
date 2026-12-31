"""Measure actual compact last-layer features with no teacher actions in the runner."""

import subprocess
import sys
from pathlib import Path

import dense_boundary_trial as b
import dense_narrow_logic as narrow
from binding_portable import checksum
from skills_probe import digest
from width_study import read

e, u, c = b.e, b.u, b.c
ROOT = u.ROOT / "deliberation"
UNION, LOCAL = FILES = (u.UNION, u.s.LOCAL)
DIM = 3072
TRAIN = 160
GUARD = 96
COUNT = TRAIN + GUARD
CALIB = b.n.d
CMD = (*e.m.rank.g.c.d.job().command[:-2], "dense_deliberation_capture.py")


def width(k):
    return {UNION: u.p.FULL, LOCAL: u.p.CUT}[k]


def base(k):
    width(k)
    if k == UNION:
        info = u.verify(k)
        if info["widths"][-1] != width(k):
            raise ValueError("Unexpected final width")
        return info, u.paths(k)
    files = u.s.verify(k)
    shape = u.p.shape([])
    return {
        **shape,
        **u.s.files(k)[1],
        "bytes": sum(f.stat().st_size for f in files),
    }, files


def executable(k):
    return ROOT / k / "capture"


def marker(k):
    return ROOT / k / "observed.json"


def trace(k):
    return ROOT / k / "activations.bin"


def sources(k):
    header, body, code = narrow.sources()
    p = u.p
    removed = (18 if k == UNION else 26) * (p.FULL - p.CUT) * 3 * DIM
    expected = 3244981248 - removed
    old = f"{narrow.SIZE}ULL"
    ff = f"int FF={narrow.HIDDEN};"
    if body.count(old) != 1 or code.count(ff) != 1:
        raise ValueError("Changed observation source")
    return (
        header,
        body.replace(old, f"{expected}ULL"),
        code.replace(ff, f"int FF={width(k)};"),
    )


def prompts():
    inputs = b.cases.checked()[:TRAIN]
    cards = CALIB.inputs()[:GUARD]
    ids = [q[0] for q in inputs + cards]
    if len(ids) != COUNT or len(set(map(tuple, ids))) != COUNT:
        raise ValueError("Repeated history")
    return ids


def spec(k):
    info, paths = base(k)
    ids = prompts()
    return {
        "study": checksum(Path(__file__)),
        "source": digest(sources(k)),
        "exe": checksum(executable(k)),
        "runtime": e.m.p.runtime(),
        "inputs": digest(ids),
        "panels": [read(f)["digest"] for f in (b.cases.READY, CALIB.INPUTS)],
        "file": k,
        "width": width(k),
        **{j: info[j] for j in ("model", "adapter", "parameters", "bytes")},
    }, paths


def checked(k, path=None):
    cfg, _ = spec(k)
    data = c.load(path or marker(k), cfg)
    if (
        checksum(trace(k)) != data["trace"]
        or trace(k).stat().st_size != 4 * COUNT * (width(k) + DIM)
        or any(
            n != len(tokens)
            for (n, _, _), tokens in zip(data["scores"], prompts(), strict=True)
        )
    ):
        raise ValueError("Capture mismatch")
    return data


def build(k):
    folder = executable(k).parent
    folder.mkdir(exist_ok=True, parents=True)
    for name, text in zip(
        ("network_head.h", "network_body.h", "observe.cpp"), sources(k), strict=True
    ):
        (folder / name).write_text(text)
    e.m.p.p.BUILD.build(folder / "observe.cpp", executable(k))


def capture(k):
    if marker(k).exists():
        return checked(k)
    build(k)
    cfg, paths = spec(k)
    ids = prompts()
    payload = f"{COUNT} 1\n" + "".join(
        f"-{len(seq)}\n" + " ".join(map(str, seq)) + "\n" for seq in ids
    )
    tmp = trace(k).with_suffix(".partial")
    log = trace(k).with_suffix(".log")
    with log.open("wb") as err:
        raw = subprocess.check_output(
            [executable(k), *paths, tmp, "gpu"],
            input=payload.encode(),
            stderr=err,
            env=e.m.p.env(),
        )
    rows = narrow.a.decode(raw, COUNT)
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Incomplete offload")
    tmp.replace(trace(k))
    doc = {"trace": checksum(trace(k)), "scores": rows}
    c.save(marker(k), cfg, doc, lambda f: checked(k, f))
    print("Verified", k, len(rows), "histories", width(k), flush=True)


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "deliberation-features-" + k,
            marker(k),
            (*CMD, k),
            (u.DONE, CALIB.INPUTS, b.cases.READY, b.marker(b.TEACHER)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        capture(sys.argv[1])
