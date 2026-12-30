"""Decompose numerical drift with isolated prompts and parallel fixed-history decoding."""

import math
import os
import random
import subprocess
import sys
from pathlib import Path

import dense_request_order as b
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c = b.t.c
BUILD = c.trace.v.runner.BUILD
CUDA = c.trace.v.layer_runtime.DEST
ROOT = b.ROOT / "paths"
CPP = Path(__file__).with_suffix(".cpp")
EXE, READY = ROOT / "compare", ROOT / "build.json"
DRAWS = (1, 2)
RUNS = (0, 1, 2, 3, 4, 5, 9, 6)
COMPS = ((0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (3, 4), (3, 5))
N, STEPS = 24, 96


def tag(a, z):
    return f"{a}-{z}"


def runtime():
    return {
        "driver": checksum(Path(__file__)),
        "source": checksum(CPP),
        "build": checksum(Path(BUILD.__file__)),
        "runtime": checksum(CUDA / "libllama.so.1"),
        **{
            k: checksum(BUILD.BIN / f"lib{k}.so")
            for k in ("ggml", "ggml-base", "ggml-cuda", "ggml-cpu")
        },
    }


def built(file=READY):
    info = c.load(file, runtime())
    if info != {"binary": checksum(EXE)}:
        raise ValueError("Changed native probe")
    return info


def build():
    if READY.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    BUILD.build(CPP, EXE)
    c.save(READY, runtime(), {"binary": checksum(EXE)}, built)


def order(draw):
    if draw not in DRAWS:
        raise ValueError("Wrong draw")
    ids = list(range(N))
    random.Random(802401 + draw).shuffle(ids)
    if not 3 <= sum(i < N // 2 for i in ids[: N // 2]) <= 9:
        raise ValueError("Poor mixing")
    return ids


def cases(draw, panel):
    qs, _, ids = panel[0]
    items = [
        q
        for d in b.h.UNAIDED
        for q in [
            v for v in qs if v.domain == d and v.uid.startswith(f"draw{draw - 1}-")
        ][:4]
    ]
    inputs = [ids[b.live.DIRECT, q.prompt] for q in items]
    if (
        len(items) != N
        or len(set(map(tuple, inputs))) != N
        or any(not 4 <= len(x) <= 300 or x[-1] != 34 for x in inputs)
        or any(
            x.uid[:-1] != y.uid[:-1] or x.answer == y.answer
            for x, y in zip(items[::2], items[1::2], strict=True)
        )
    ):
        raise ValueError("Incomplete draw")
    return inputs


def marker(arm, draw):
    b.source(arm)
    order(draw)
    return ROOT / f"{arm}-{draw}.json"


def setup(arm, draw):
    panel = b.h.dataset()
    first = b.marker(arm, b.FIRST)
    plan = read(first)["plan"]
    mixed = b.marker(arm, b.CHANGED)
    b.checked(arm, b.FIRST, panel)
    b.checked(arm, b.CHANGED, panel)
    ids = cases(draw, panel)
    return {
        "draw": draw,
        "file": arm,
        "sequences": digest(ids),
        "batch": order(draw),
        "build": built()["binary"],
        "runtime": runtime(),
        "model": plan["model"],
        "adapter": plan["adapter"],
        "references": [read(p)["checksum"] for p in (first, mixed)],
    }, ids


def validate(data):
    if (
        set(data) != {"times", "pairs"}
        or set(data["times"]) != {str(k) for k in RUNS}
        or set(data["pairs"]) != {tag(*x) for x in COMPS}
    ):
        raise ValueError("Missing run")
    for timing in data["times"].values():
        if len(timing) != 2 or any(not 0 < t < math.inf for t in timing):
            raise ValueError("Bad time")
    lengths = None
    for rows in data["pairs"].values():
        ns = [r[0] for r in rows]
        if len(ns) != N or (lengths is not None and lengths != ns):
            raise ValueError("Mismatched history")
        lengths = ns
        for n, changed, first, moved, gap, peak, initial in rows:
            if (
                not all(type(j) == int for j in (n, changed, first, moved))
                or not 1 <= n <= STEPS
                or not 0 <= changed <= moved <= n
                or not 0 <= initial <= peak < math.inf
                or (not moved and peak != 0)
                or (not changed and (first != 0 or gap != -1))
                or (
                    changed
                    and (not 1 <= first <= n + 1 - changed or not 0 <= gap < math.inf)
                )
            ):
                raise ValueError("Invalid contrast")
    return data


def parse(text):
    lines = iter(text.splitlines())
    times, pairs = {}, {}
    for mode in RUNS:
        kind, key, *vals = next(lines).split()
        if kind != "RUN" or key != str(mode):
            raise ValueError("Unexpected phase")
        times[key] = list(map(float, vals))
    for a, z in COMPS:
        rows = []
        for j in range(N):
            head, *vals = next(lines).split()
            if (
                head != "PAIR"
                or list(map(int, vals[:3])) != [a, z, j]
                or len(vals) != 10
            ):
                raise ValueError("Unexpected pair")
            rows.append([*map(int, vals[3:7]), *map(float, vals[7:])])
        pairs[tag(a, z)] = rows
    if next(lines) != "VERIFIED" or list(lines):
        raise ValueError("Incomplete replay")
    return validate({"times": times, "pairs": pairs})


def checked(arm, draw, file=None, cfg=None):
    return validate(c.load(file or marker(arm, draw), cfg or setup(arm, draw)[0]))


def run(arm, draw):
    dest = marker(arm, draw)
    if dest.exists():
        return checked(arm, draw)
    cfg, ids = setup(arm, draw)
    adapter = b.source(arm).adapter(b.K, arm)
    model = b.t.a.p.paths(b.K)[0]

    def check():
        if (
            checksum(model) != cfg["model"]
            or checksum(adapter) != cfg["adapter"]
            or runtime() != cfg["runtime"]
            or built()["binary"] != cfg["build"]
        ):
            raise ValueError("Changed probe or weights")

    check()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(CUDA) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    payload = (
        " ".join(map(str, order(draw)))
        + "\n"
        + "".join(" ".join(map(str, [len(p), *p])) + "\n" for p in ids)
    )
    log = dest.with_suffix(".log")
    with log.open("w") as err:
        result = subprocess.run(
            [str(EXE), str(model), str(adapter)],
            input=payload,
            env=env,
            stderr=err,
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
    if "offloaded 27/27 layers to GPU" not in log.read_text(errors="replace"):
        raise ValueError("Unexpected placement")
    check()
    data = parse(result.stdout)
    c.save(dest, cfg, data, lambda z: checked(arm, draw, z, cfg))
    print(
        "Verified decision changes",
        arm,
        draw,
        {k: sum(r[1] for r in rows) for k, rows in data["pairs"].items()},
        flush=True,
    )


def jobs():
    from campaign import Work

    base = (*c.d.job().command[:-2], "dense_batch_path.py")
    yield Work("batch-path-compile", READY, (*base, "build"), ())
    for arm in b.ARMS:
        for draw in DRAWS:
            yield Work(
                f"batch-path-{arm}-{draw}",
                marker(arm, draw),
                (*base, arm, str(draw)),
                (READY, b.marker(arm, b.FIRST), b.marker(arm, b.CHANGED)),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1], int(sys.argv[2]))
