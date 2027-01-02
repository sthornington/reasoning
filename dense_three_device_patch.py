"""Matched CPU/GPU interventions with whole-prefix checks and independent end scores."""

import math
import os
import struct
import subprocess
import sys
import tempfile
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_device_native as b
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
a, t, n, D = b.a, b.t, b.n, b.D
f = t.f
PROBE, REPEAT = "discovery", "replication"
PANELS = (PROBE, REPEAT)
BANDS = {PROBE: (0, 3), REPEAT: (3, 9)}
BASE = f.POOL
VEC = struct.Struct(f"<{n.D}f")
ROW = struct.Struct(f"<{n.D + 1}f")


def marker(panel):
    if panel not in PANELS:
        raise ValueError("Unknown backend investigation")
    return b.ROOT / (panel + ".json")


def inputs(panel):
    low, high = BANDS[panel]
    return a.p.all_requests([v for v in a.panel(a.TRAIN) if low <= v.pair < high])


def ranking(rows, sites):
    denom = sum(
        (x - y) ** 2
        for _, base, changes in rows
        for x, y in zip(base, changes[D][0], strict=True)
    )
    if not denom > 0:
        raise ValueError("No endpoint difference")

    def score(site):
        return sum(
            (back - y) ** 2 - (front - y) ** 2
            for _, _, changes in rows
            for front, back, y in zip(*changes[site], changes[D][0], strict=True)
        ) / (2 * denom)

    return {site: score(site) for site in sites if site != D}


def sites(panel):
    if panel == PROBE:
        return tuple(range(1, D + 1))
    if panel != REPEAT:
        raise ValueError("Unknown panel")
    values = ranking(checked(PROBE), sites(PROBE))
    return tuple(
        sorted({D - 1, D, max(values, key=values.get), min(values, key=values.get)})
    )


@cache
def source():
    cpu = a.checked(a.TRAIN)[0]
    gpu = n.checked(a.h.MODEL)
    ids = n.check_rows(a.marker(a.TRAIN), a.source().STORAGE, 384)[0]
    other = n.check_rows(n.marker(a.h.MODEL), n.SITES * VEC.size, 384)[0]
    requests = a.requests(a.TRAIN)
    if ids != other or len(set(requests)) != 384:
        raise ValueError("Backend token streams differ")
    return (
        cpu,
        gpu,
        {k: (i, row) for i, (k, row) in enumerate(zip(requests, ids, strict=True))},
    )


def config(panel):
    source()
    f.checked(f.POOL)
    return {
        "script": checksum(SCRIPT),
        "native": b.native.built(),
        "program": checksum(b.SCRIPT),
        "cpu": read(a.marker(a.TRAIN))["digest"],
        "gpu": read(n.marker(a.h.MODEL))["digest"],
        "source": t.validate(t.CPU)[D, f.BASE][0],
        "head": checksum(f.head(D, BASE)),
        "selection": read(marker(PROBE))["digest"] if panel == REPEAT else None,
        "panel": panel,
        "sites": list(sites(panel)),
    }


def vector(file, idx, depths, position):
    file.seek((idx * depths + position) * VEC.size)
    return VEC.unpack(file.read(VEC.size))


def project(v, w):
    norm = math.sqrt(sum(x * x for x in v))
    return tuple(
        sum(x * y for x, y in zip(v, r[:-1], strict=True)) / norm + r[-1] for r in w
    )


def records(path, prompts, layers):
    count = len(prompts)
    words = 1 + 2 + 2 * len(layers)
    size = n.FLOATS.size * words
    ids, _, _ = n.check_rows(path, size, count)
    cpu, gpu, index = source()
    if ids != [index[k][1] for k in prompts]:
        raise ValueError("Unmatched inputs")
    head = f.head(D, BASE).read_bytes()
    weights = list(ROW.iter_unpack(head[4:]))
    data = path.with_suffix(".bin").read_bytes()[: size * count]
    values = iter(n.FLOATS.iter_unpack(data))
    results = []
    with cpu.open("rb") as host, gpu.open("rb") as device:
        for prompt in prompts:
            cosine, base = next(values), next(values)
            changes = {s: (next(values), next(values)) for s in layers}
            if next(values) != base or not all(
                -1.0000001 <= x <= 1.0000001 for x in cosine
            ):
                raise ValueError("Unstable host or invalid cosine")
            for values_ in [base, *[v for pair in changes.values() for v in pair]]:
                f.c.orig.act(values_)
            idx = index[prompt][0]
            x = vector(host, idx, len(a.SITES), a.DEPTHS.index(D))
            y = vector(device, idx, n.SITES, D - 1)
            reverse = VEC.unpack(
                VEC.pack(*(2 * u - v for u, v in zip(x, y, strict=True)))
            )
            for state, scores in zip((x, y, reverse), (base, *changes[D]), strict=True):
                err = max(
                    abs(l - r)
                    for l, r in zip(project(state, weights), scores, strict=True)
                )
                if err > 1e-7:
                    raise ValueError(f"Endpoint projection mismatch {err}")
            results.append((cosine, base, changes))
    return results


@cache
def checked(panel, file=None):
    path = marker(panel)
    if n.STORE.load(file or path, config(panel)) != n.hashes(path):
        raise ValueError("Changed patch responses")
    return records(path, inputs(panel), sites(panel))


def execute(path, prompts, layers, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    _, gpu, index = source()
    queries = prompts + [
        prompts[i] for i in n.z.trial.stage.b.d.source.repeats(len(prompts))
    ]
    seq = [n.prior.encode(k) for k in queries]
    feed = (
        str(len(seq))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in seq)
    )
    lib = n.z.trial.stage.b.d.source.f.v.c.base.native.c.trace.v.layer_runtime.DEST
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        LD_LIBRARY_PATH=str(lib) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""),
    )
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        donors = Path(folder) / "paired.bin"
        with gpu.open("rb") as stream, donors.open("wb") as out:
            for k in queries:
                stream.seek(index[k][0] * n.SITES * VEC.size)
                out.write(stream.read(D * VEC.size))
        log = path.with_suffix(".log")
        with log.open("wb") as out:
            subprocess.run(
                [
                    b.native.EXE,
                    *files,
                    tmp,
                    "3",
                    f.head(D, BASE),
                    donors,
                    "".join(map(str, layers)),
                ],
                input=feed,
                env=env,
                text=True,
                check=True,
                stderr=out,
            )
        if "offloaded 10/10" in log.read_text(errors="replace"):
            raise ValueError("Expected CPU-only execution")
    Path(str(tmp) + ".ids").replace(path.with_suffix(".ids"))
    tmp.replace(path.with_suffix(".bin"))


def run(panel, smoke=False):
    dest = marker(panel)
    if not smoke and dest.exists():
        return checked(panel)
    cfg = config(panel)
    with (
        t.z.export.engine().active(a.h.MODEL) as files,
        t.z.opened(files, D) as (paths, info),
    ):
        if info != cfg["source"]:
            raise ValueError("Model changed")
        if smoke:
            dest = dest.with_name("check.json")
            subset = inputs(panel)[:2]
            execute(dest, subset, sites(panel), paths)
            print(
                "Checked two rows",
                ranking(records(dest, subset, sites(panel)), sites(panel)),
            )
            return
        execute(dest, inputs(panel), sites(panel), paths)
    n.STORE.save(dest, cfg, n.hashes(dest), lambda file: checked(panel, file))
    print("Verified causal interventions", panel, len(checked(panel)), sites(panel))


def jobs():
    from campaign import Work

    first = next(a.jobs())
    yield replace(
        first,
        key="portable-device-build",
        marker=b.native.BUILD,
        command=(*first.command[:-2], b.SCRIPT.name),
        requires=(t.native.BUILD,),
    )
    last = b.native.BUILD
    for panel in PANELS:
        yield Work(
            "portable-device-patch-" + panel,
            marker(panel),
            (
                "flock",
                ".local/device-causal.lock",
                "python3",
                "-Bu",
                SCRIPT.name,
                panel,
            ),
            (
                last,
                f.marker(BASE),
                t.marker(t.CPU, len(t.settings(t.CPU))),
                n.marker(a.h.MODEL),
            ),
        )
        last = marker(panel)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["smoke"]:
            run(PROBE, True)
        else:
            run(*sys.argv[1:])
