"""Replay every exported width on identical held native inputs, then reload the parent."""

import os
import subprocess
import sys
from pathlib import Path
from time import monotonic

import dense_scale_carry_pack as pack
from binding_portable import checksum
from skills_probe import digest
from width_study import read

s, j = pack.study, pack.j
z = s.z
ROOT = pack.ROOT / "boundary"
SCRIPT = Path(__file__)
EXE = ROOT / "capture"
BUILD = ROOT / "build.json"
ORDER = (
    "padded",
    *(m + str(n) for n in s.CUTS for m in ("joint", "block", "signs", "last", "carry")),
    "reopen",
)


def marker(m):
    if m not in ORDER:
        raise ValueError("Unknown capture")
    return ROOT / (m + ".json")


def source():
    value = z.source()
    for lhs, rhs in [
        (
            "mp.n_gpu_layers = 0;",
            'check(llama_supports_gpu_offload(), "GPU not linked"); mp.n_gpu_layers = 99;',
        ),
        (
            "cp.offload_kqv = cp.op_offload = false;",
            "cp.offload_kqv = cp.op_offload = true;",
        ),
    ]:
        if value.count(lhs) != 1:
            raise ValueError("Native sampler changed")
        value = value.replace(lhs, rhs)
    return value


def stamp():
    return {
        "sampling": z.stamp(),
        "source": digest(source()),
        "driver": checksum(SCRIPT),
    }


def built(file=BUILD):
    item = j.c.load(file, stamp())
    if checksum(EXE) != item["sha"]:
        raise ValueError("Executable changed")
    return item


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(source())
    z.RUNNER.build(cpp, EXE)
    j.c.save(BUILD, stamp(), {"sha": checksum(EXE)}, built)


def deployment(m):
    if m in ("padded", "reopen"):
        return pack.d.original("padded")
    return pack.deployment(m)


def cfg(m):
    return {
        "runner": built(),
        "tag": m,
        "files": read(pack.READY)["digest"],
        "inputs": digest(z.inputs(z.HELD)),
        "model": deployment(m)[1],
    }


def common(a, b):
    length = z.STEPS * z.WIDTH * 4
    with a.open("rb") as f, b.open("rb") as g:
        for pos, _ in z.blocks(z.HELD):
            f.seek(pos)
            g.seek(pos)
            first = f.read(length)
            if len(first) != length or first != g.read(length):
                raise ValueError("Different input to first edited layer")


def checked(m, file=None, verify=False):
    path = marker(m)
    doc = j.c.load(file or path, cfg(m))
    raw = path.with_suffix(".bin")
    if (
        not 0 < doc["seconds"] < 7200
        or len(doc["rows"]) != z.N
        or raw.stat().st_size != sum(v for _, v in z.blocks(z.HELD))
    ):
        raise ValueError("Missing activation")
    if m == "reopen" and doc["sha"] != checked("padded")["sha"]:
        raise ValueError("Parent changed after restoration")
    if verify:
        if checksum(raw) != doc["sha"] or z.validate(raw, z.HELD) != doc["rows"]:
            raise ValueError("Changed activation")
        common(raw, marker("padded").with_suffix(".bin"))
    return doc


def run(m):
    path = marker(m)
    if path.exists():
        return checked(m, verify=True)
    config = cfg(m)
    _, ref, paths = deployment(m)
    z.r.t.a.verify(ref, paths)
    tmp = path.with_suffix(".partial")
    items = z.inputs(z.HELD)
    content = [
        str(len(items)),
        *[" ".join(map(str, [len(x), *x, *ix])) for x, ix in items],
    ]
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(z.RUNTIME)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    log = path.with_suffix(".log")
    start = monotonic()
    with log.open("wb") as h:
        subprocess.run(
            [EXE, *paths, tmp, "4"],
            input="\n".join(content) + "\n",
            text=True,
            stderr=h,
            env=env,
            check=True,
        )
    sec = monotonic() - start
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Incomplete GPU load")
    data = {"seconds": sec, "rows": z.validate(tmp, z.HELD), "sha": checksum(tmp)}
    z.r.t.a.verify(ref, paths)
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, config, data, lambda file: checked(m, file, True))
    print("Verified reloaded activations", m, len(items), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "carry-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (),
    )
    deps = [BUILD, pack.READY, s.TEST]
    for m in ORDER:
        yield Work(
            "carry-boundary-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            build()
        else:
            run(sys.argv[1])
